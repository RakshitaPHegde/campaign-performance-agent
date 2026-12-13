"""Independent SQL-based full-run evaluator: verifies output.csv + traces without reusing agent engine code."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config import (
    BRIEFS_DIR,
    DEFAULT_OUTPUT_CSV,
    EVALUATION_MD,
    MARKETING_REQUESTS_CSV,
    OUTPUT_CSV_COLUMNS,
    SQLITE_FILES,
    TRACES_DIR,
    USAGE_REPORT_MD,
)


def _opt_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    return float(s) if s != "" else None


def _load_requests_raw(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "case_id": raw["case_id"].strip(),
                    "campaign_id": raw["campaign_id"].strip(),
                    "question": raw["question"].strip(),
                    "as_of": raw["as_of"].strip(),
                    "decision_deadline": raw["decision_deadline"].strip(),
                    "budget_usd": float(raw["budget_usd"]),
                    "objective": raw["objective"].strip(),
                    "success_event": raw["success_event"].strip(),
                    "outcome_value_usd": _opt_float(raw.get("outcome_value_usd")),
                    "incentive_cost_usd": _opt_float(raw.get("incentive_cost_usd")),
                    "secondary_metric": raw["secondary_metric"].strip(),
                    "secondary_operator": raw["secondary_operator"].strip(),
                    "secondary_limit_pct": float(raw["secondary_limit_pct"]),
                }
            )
    return rows


def _load_brief_paths() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for md_path in sorted(BRIEFS_DIR.glob("*.md")):
        txt = md_path.read_text(encoding="utf-8")
        m = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", txt)
        if m:
            mapping[m.group(1).strip()] = str(md_path.relative_to(BRIEFS_DIR.parent.parent)).replace("\\", "/")
    return mapping


def _eval_parse_shared_cap(question: str, as_of: str) -> dict[str, Any] | None:
    m_cov = re.search(
        r"shared\s+cap\s+(?:covers|applies\s+to|across)\s+([^.?!]+?)(?:\s+together|\.|!|\?|$)",
        question,
        flags=re.IGNORECASE,
    )
    if not m_cov:
        return None
    ad_ids = sorted(set(re.findall(r"\bad_\d+\b", m_cov.group(1), flags=re.IGNORECASE)))
    if len(ad_ids) < 2:
        return None

    dated: list[tuple[str, float]] = []
    for m in re.finditer(
        r"shared\s+cap\s+(?:published\s+and\s+)?effective\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
        question,
        flags=re.IGNORECASE,
    ):
        if m.group(1) <= as_of:
            dated.append((m.group(1), float(m.group(2))))
    if dated:
        dated.sort(key=lambda x: x[0], reverse=True)
        return {"ad_ids": ad_ids, "effective_on": dated[0][0], "max_spend_usd": dated[0][1]}

    if re.search(r"shared\s+cap\s+(?:published\s+and\s+)?effective\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})", question, flags=re.IGNORECASE):
        return None
    m_u = re.search(r"shared\s+cap(?:\s+of|\s+is|\s+at)?\s+\$(\d+(?:\.\d+)?)", question, flags=re.IGNORECASE)
    if m_u:
        return {"ad_ids": ad_ids, "effective_on": as_of, "max_spend_usd": float(m_u.group(1))}
    return None


def _eval_parse_question_contributions(question: str, as_of: str) -> dict[str, float]:
    dated: dict[str, list[tuple[str, float]]] = {}
    undated: dict[str, float] = {}
    for sent in re.split(r"(?<=[.!?])\s+", question):
        s = sent.strip()
        if not s:
            continue
        s_low = s.lower()
        if "not approved" in s_low or "next-cycle" in s_low or "next cycle" in s_low:
            continue
        dates = re.findall(r"(?:effective|published(?:\s+and\s+effective)?)\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})", s, flags=re.IGNORECASE)
        if not dates and "contribution" in s_low:
            dates = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", s)
        eff = max(dates) if dates else None
        if eff is not None and eff > as_of:
            continue
        found: dict[str, float] = {}
        for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s*(?:per\s+[a-z\s-]+?)?\s+for\s+(ad_\d+)", s, flags=re.IGNORECASE):
            found[m.group(2)] = float(m.group(1))
        for m in re.finditer(r"(ad_\d+)\s*(?::|is|at|=)\s*\$(\d+(?:\.\d+)?)", s, flags=re.IGNORECASE):
            found.setdefault(m.group(1), float(m.group(2)))
        for aid, val in found.items():
            if eff is not None:
                dated.setdefault(aid, []).append((eff, val))
            else:
                undated.setdefault(aid, val)
    out = dict(undated)
    for aid, pairs in dated.items():
        pairs.sort(key=lambda x: x[0], reverse=True)
        out[aid] = pairs[0][1]
    return out


def _eval_parse_limit_contribution(reason: str) -> float | None:
    r_low = reason.lower()
    if "not approved" in r_low or "next-cycle" in r_low or "next cycle" in r_low:
        return None
    m = re.search(r"Contribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)\s*(?:per\s+qualifying|before\s+incentive)?", reason, flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def _eval_check_secondary(val_pct: float | None, op: str, limit_pct: float) -> bool | None:
    if val_pct is None:
        return None
    if op == "<=":
        return val_pct <= limit_pct + 1e-9
    if op == ">=":
        return val_pct >= limit_pct - 1e-9
    return None


def _eval_detect_block_mode(question: str, active_limit: dict[str, Any] | None) -> str | None:
    q_low = question.lower()
    r_low = (active_limit.get("reason") or "").lower() if active_limit else ""
    if "full-budget alternative" in q_low or "full budget alternative" in q_low:
        return "full_budget_alt"
    if "full $" in r_low and "booking" in r_low:
        return "full_budget_alt"
    if "no partial block" in q_low or "indivisible booking" in r_low or "no partial placement" in r_low:
        return "indivisible_block"
    return None


def _eval_required_outputs(
    req: dict[str, Any],
    ab_rows: list[dict[str, Any]],
    vs_rows: list[dict[str, Any]],
    placements: dict[tuple[str, str], dict[str, Any]],
) -> tuple[bool, bool]:
    """Independently determine whether the request requires a creative recommendation and/or a test proposal."""
    q = req["question"]
    q_low = q.lower()

    # Check conditional zero-outcome creative test instruction
    m_cond = re.search(
        r"recommend\s+a\s+follow-up\s+creative\s+test\s+for\s+(ad_\d+)\s+only\s+if\s+the\s+current\s+cohort\s+has\s+a\s+settled\s+count\s+of\s+zero",
        q_low,
    )
    if m_cond:
        target_ad = m_cond.group(1)
        settled_vals = [
            p["qualifying_outcomes"]
            for (_sid, aid), p in placements.items()
            if aid == target_ad and p["ad_source"] == "campaign" and p["outcome_status"] == "confirmed"
        ]
        cond_met = bool(settled_vals) and min(settled_vals) == 0
        return cond_met, cond_met

    has_vid_opp = False
    if vs_rows:
        by_deliv: dict[str, list[dict[str, Any]]] = {}
        for v in vs_rows:
            by_deliv.setdefault(v["delivery_id"], []).append(v)
        for segs in by_deliv.values():
            segs_s = sorted(segs, key=lambda x: x["segment_start_ms"])
            op = segs_s[0]
            op_r = (100.0 * (op["cta_clicks"] or 0) / op["playbacks_at_start"]) if op["playbacks_at_start"] > 0 else 0.0
            for c in segs_s[1:]:
                c_r = (100.0 * (c["cta_clicks"] or 0) / c["playbacks_at_start"]) if c["playbacks_at_start"] > 0 else 0.0
                if (c["cta_clicks"] or 0) > 0 and c_r > op_r:
                    has_vid_opp = True
                    break

    asks_video = any(k in q_low for k in ("video", "opening", "timestamp", "opener", "cut", "playbacks", "playback window"))
    asks_peer = any(k in q_low for k in ("peer", "borrow", "engagement target", "suggest one idea"))
    asks_placement = bool(
        re.search(
            r"what exactly should we keep visible|placement approval requires|what visual (?:element|cue) (?:should carry over|must survive)|say what should stay|check the signed render|signed creative and destination conditions|signed storefront artwork clearance|what must be displayed|say what the caption and button need to retain|decide what can go live today",
            q_low,
        )
    )
    asks_ab_creative = bool(
        re.search(
            r"credits a single creative edit|apply the proposed creative edit|can we credit the new opening|say how to revise the comparison",
            q_low,
        )
    )
    asks_explicit_test = bool(
        re.search(
            r"\bpropose\b|recommend a test|recommend a comparison|a/b test|\bexperiment\b|follow-up|what to test|test next|test the|"
            r"how would you test|design a test|design a comparison|sketch the|draft a controlled|text-only a/b|testable|justify switching|"
            r"separate test|test slot|opening test|wants to try an earlier|new creative|creative brief|"
            r"should [^.?!]+ appear before|would [^.?!]+ improve|draft creative question",
            q_low,
        )
    )

    requires_creative = bool(
        (has_vid_opp and (asks_video or any(k in q_low for k in ("test", "propose", "edit"))))
        or asks_peer
        or asks_placement
        or (asks_ab_creative and bool(ab_rows))
        or asks_explicit_test
    )

    # Check if AB test is confounded or has contaminated pooling
    ab_confounded = False
    if ab_rows:
        changed_txt = " ".join(r["changed_element"] for r in ab_rows).lower()
        assign_txt = " ".join(r["assignment_method"] for r in ab_rows).lower()
        if any(k in changed_txt for k in ("cta changed", "cta difference", "also changed", "also reports", "two changes")):
            ab_confounded = True
        if any(k in assign_txt for k in ("audience expansion", "unlinked roster", "household overlap", "cannot be joined")):
            ab_confounded = True

    requires_test = bool(
        asks_explicit_test
        or (has_vid_opp and asks_video)
        or ab_confounded
    )
    return requires_creative, requires_test


class IndependentSQLVerifier:
    """Opens independent read-only SQLite connections to verify agent output without reusing agent code."""

    def __init__(self) -> None:
        self._conns: dict[str, sqlite3.Connection] = {}
        for key, path in SQLITE_FILES.items():
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            self._conns[key] = conn

    def close(self) -> None:
        for c in self._conns.values():
            c.close()
        self._conns.clear()

    def build_ground_truth(self, req: dict[str, Any], brief_paths: dict[str, str]) -> dict[str, Any]:
        as_of = req["as_of"]
        scopes = [
            dict(r)
            for r in self._conns["case_scopes"].execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (req["case_id"],)
            )
        ]
        scope_ids = [s["scope_id"] for s in scopes]
        scopes_by_id = {s["scope_id"]: s for s in scopes}

        ads = [
            dict(r)
            for r in self._conns["ads"].execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id", (req["campaign_id"],)
            )
        ]
        ads_by_id = {a["ad_id"]: a for a in ads}

        deliveries: list[dict[str, Any]] = []
        if scope_ids:
            qm = ",".join("?" * len(scope_ids))
            deliveries = [
                dict(r)
                for r in self._conns["delivery_report"].execute(
                    f"SELECT * FROM delivery_report WHERE scope_id IN ({qm}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*scope_ids, as_of),
                )
            ]
        deliv_ids = [d["delivery_id"] for d in deliveries]

        latest_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
        latest_secondaries: dict[tuple[str, str], dict[str, Any]] = {}
        ab_rows: list[dict[str, Any]] = []
        vs_rows: list[dict[str, Any]] = []

        if deliv_ids:
            dq = ",".join("?" * len(deliv_ids))
            for r in self._conns["outcome_reports"].execute(
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({dq}) AND reported_on <= ? ORDER BY delivery_id, event, reported_on DESC, report_id DESC",
                (*deliv_ids, as_of),
            ):
                k = (r["delivery_id"], r["event"])
                if k not in latest_outcomes:
                    latest_outcomes[k] = dict(r)

            for r in self._conns["secondary_reports"].execute(
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({dq}) AND reported_on <= ? ORDER BY delivery_id, metric, reported_on DESC, report_id DESC",
                (*deliv_ids, as_of),
            ):
                k = (r["delivery_id"], r["metric"])
                if k not in latest_secondaries:
                    latest_secondaries[k] = dict(r)

            comp_ids = [
                r["comparison_id"]
                for r in self._conns["ab_tests"].execute(
                    f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({dq}) AND reported_on <= ? ORDER BY comparison_id",
                    (*deliv_ids, as_of),
                )
            ]
            if comp_ids:
                cq = ",".join("?" * len(comp_ids))
                ab_rows = [
                    dict(r)
                    for r in self._conns["ab_tests"].execute(
                        f"SELECT * FROM ab_tests WHERE comparison_id IN ({cq}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                        (*comp_ids, as_of),
                    )
                ]
            vs_rows = [
                dict(r)
                for r in self._conns["video_segment_metrics"].execute(
                    f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({dq}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                    (*deliv_ids, as_of),
                )
            ]

        active_limits: dict[tuple[str, str], dict[str, Any]] = {}
        if scope_ids:
            qm = ",".join("?" * len(scope_ids))
            for r in self._conns["ad_limits"].execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({qm}) AND effective_on <= ? AND reported_on <= ?
                ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC, limit_id DESC
                """,
                (*scope_ids, as_of, as_of),
            ):
                k = (r["scope_id"], r["ad_id"])
                if k not in active_limits:
                    active_limits[k] = dict(r)

        # Valid source IDs
        valid_source_ids: set[str] = {req["case_id"], req["campaign_id"]}
        if req["campaign_id"] in brief_paths:
            valid_source_ids.add(brief_paths[req["campaign_id"]])
        for s in scopes:
            valid_source_ids.add(s["scope_id"])
        for a in ads:
            valid_source_ids.add(a["ad_id"])
        for d in deliveries:
            valid_source_ids.add(d["delivery_id"])
        for r in list(latest_outcomes.values()) + list(latest_secondaries.values()):
            valid_source_ids.add(r["report_id"])
        for l in active_limits.values():
            valid_source_ids.add(l["limit_id"])
        for ab in ab_rows:
            valid_source_ids.add(ab["comparison_id"])
            valid_source_ids.add(ab["delivery_id"])
        for vs in vs_rows:
            valid_source_ids.add(vs["segment_report_id"])

        # Peer source IDs & extra AB delivery report IDs
        peer_ad_ids = [a["ad_id"] for a in ads if a["ad_source"] == "peer"]
        if peer_ad_ids:
            pq = ",".join("?" * len(peer_ad_ids))
            peer_delivs = [
                dict(r)
                for r in self._conns["delivery_report"].execute(
                    f"SELECT * FROM delivery_report WHERE ad_id IN ({pq}) AND delivery_date <= ?",
                    (*peer_ad_ids, as_of),
                )
            ]
            pdids = [d["delivery_id"] for d in peer_delivs]
            for d in peer_delivs:
                valid_source_ids.add(d["delivery_id"])
            if pdids:
                pdq = ",".join("?" * len(pdids))
                for r in self._conns["outcome_reports"].execute(
                    f"SELECT report_id FROM outcome_reports WHERE delivery_id IN ({pdq}) AND reported_on <= ?", (*pdids, as_of)
                ):
                    valid_source_ids.add(r["report_id"])
                for r in self._conns["secondary_reports"].execute(
                    f"SELECT report_id FROM secondary_reports WHERE delivery_id IN ({pdq}) AND reported_on <= ?", (*pdids, as_of)
                ):
                    valid_source_ids.add(r["report_id"])
                for r in self._conns["video_segment_metrics"].execute(
                    f"SELECT segment_report_id FROM video_segment_metrics WHERE delivery_id IN ({pdq}) AND reported_on <= ?", (*pdids, as_of)
                ):
                    valid_source_ids.add(r["segment_report_id"])

        extra_ab_dids = sorted({ab["delivery_id"] for ab in ab_rows if ab["delivery_id"] not in set(deliv_ids)})
        if extra_ab_dids:
            eq = ",".join("?" * len(extra_ab_dids))
            for r in self._conns["outcome_reports"].execute(
                f"SELECT report_id FROM outcome_reports WHERE delivery_id IN ({eq}) AND reported_on <= ?", (*extra_ab_dids, as_of)
            ):
                valid_source_ids.add(r["report_id"])
            for r in self._conns["secondary_reports"].execute(
                f"SELECT report_id FROM secondary_reports WHERE delivery_id IN ({eq}) AND reported_on <= ?", (*extra_ab_dids, as_of)
            ):
                valid_source_ids.add(r["report_id"])

        # Independent placement metric recomputation
        q_contribs = _eval_parse_question_contributions(req["question"], as_of)
        incentive = req["incentive_cost_usd"] or 0.0
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in deliveries:
            grouped.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

        placements: dict[tuple[str, str], dict[str, Any]] = {}
        for (sid, aid), dlist in sorted(grouped.items()):
            scope = scopes_by_id.get(sid)
            ad = ads_by_id.get(aid)
            if not scope or not ad:
                continue

            spend = round(sum(float(d["spend_usd"]) for d in dlist), 2)
            out_cnt = 0
            has_out = False
            out_pend = False
            for d in dlist:
                rep = latest_outcomes.get((d["delivery_id"], req["success_event"]))
                if rep and rep["stage"] == "outcome":
                    has_out = True
                    if rep["count"] is None:
                        out_pend = True
                    else:
                        out_cnt += int(rep["count"])
            if not has_out:
                out_status = "unavailable"
                q_out: int | None = None
            elif out_pend:
                out_status = "pending"
                q_out = None
            else:
                out_status = "confirmed"
                q_out = out_cnt

            sec_num = 0
            sec_den = 0
            has_sec = False
            sec_pend = False
            for d in dlist:
                rep = latest_secondaries.get((d["delivery_id"], req["secondary_metric"]))
                if rep:
                    has_sec = True
                    if rep["numerator"] is None or rep["denominator"] is None:
                        sec_pend = True
                    else:
                        sec_num += int(rep["numerator"])
                        sec_den += int(rep["denominator"])
            if not has_sec or (not sec_pend and sec_den == 0):
                sec_status = "unavailable"
                sec_pct: float | None = None
            elif sec_pend:
                sec_status = "pending"
                sec_pct = None
            else:
                sec_status = "confirmed"
                sec_pct = round(100.0 * sec_num / sec_den, 2)

            meets = _eval_check_secondary(sec_pct, req["secondary_operator"], req["secondary_limit_pct"])
            lim = active_limits.get((sid, aid))
            scope_cap = float(scope["max_spend_usd"]) if scope["max_spend_usd"] is not None else None
            ad_cap = float(lim["max_spend_usd"]) if (lim and lim["max_spend_usd"] is not None) else None
            if scope_cap is not None and ad_cap is not None:
                eff_cap: float | None = min(scope_cap, ad_cap)
            else:
                eff_cap = scope_cap if scope_cap is not None else ad_cap

            lim_contrib = _eval_parse_limit_contribution(lim["reason"]) if lim else None
            gross_u = lim_contrib if lim_contrib is not None else q_contribs.get(aid, req["outcome_value_usd"])
            net_u = (gross_u - incentive) if gross_u is not None else None
            bmode = _eval_detect_block_mode(req["question"], lim)
            bprice = ad_cap if bmode else None
            proj_out: int | None = None
            proj_nv: float | None = None

            if req["objective"] == "cost_per_outcome":
                if q_out is not None and q_out > 0:
                    p_val: float | None = round(spend / q_out, 2)
                    p_status = "confirmed"
                elif out_status == "pending":
                    p_val = None
                    p_status = "pending"
                else:
                    p_val = None
                    p_status = "unavailable"
            elif req["objective"] == "net_value":
                if q_out is not None and net_u is not None:
                    p_val = round(q_out * net_u - spend, 2)
                    p_status = "confirmed"
                    if bmode and bprice is not None and spend > 0:
                        proj_out = math.floor(bprice * q_out / spend)
                        proj_nv = round(proj_out * net_u - bprice, 2)
                elif out_status == "pending":
                    p_val = None
                    p_status = "pending"
                else:
                    p_val = None
                    p_status = "unavailable"
            else:  # max_confirmed_outcomes
                if q_out is not None:
                    p_val = float(q_out)
                    p_status = "confirmed"
                    if bmode and bprice is not None and spend > 0:
                        proj_out = math.floor(bprice * q_out / spend)
                elif out_status == "pending":
                    p_val = None
                    p_status = "pending"
                else:
                    p_val = None
                    p_status = "unavailable"

            reasons: list[str] = []
            if ad["ad_source"] != "campaign":
                reasons.append("peer_ad_not_bookable")
            if scope["eligible"] != 1:
                reasons.append("scope_ineligible")
            if out_status != "confirmed" or (q_out or 0) <= 0:
                reasons.append(f"outcome_{out_status}")
            if meets is not True:
                reasons.append("secondary_failed_or_pending")
            if eff_cap is not None and eff_cap <= 0:
                reasons.append("zero_spend_cap")
            if lim and lim["remaining_capacity"] is not None and int(lim["remaining_capacity"]) <= 0:
                reasons.append("zero_remaining_capacity")
            if req["objective"] == "net_value":
                if bmode == "full_budget_alt":
                    if proj_nv is None or proj_nv <= 0:
                        reasons.append("non_positive_projected_net_value")
                elif p_val is None or p_val <= 0:
                    reasons.append("non_positive_net_value")

            placements[(sid, aid)] = {
                "scope_id": sid,
                "ad_id": aid,
                "ad_source": ad["ad_source"],
                "scope": scope,
                "active_limit": lim,
                "spend_usd": spend,
                "qualifying_outcomes": q_out,
                "outcome_status": out_status,
                "secondary_numerator": sec_num if (has_sec and not sec_pend) else None,
                "secondary_denominator": sec_den if has_sec else None,
                "secondary_value_pct": sec_pct,
                "secondary_status": sec_status,
                "meets_limit": meets,
                "primary_value": p_val,
                "primary_status": p_status,
                "projected_outcomes": proj_out,
                "projected_net_value_usd": proj_nv,
                "effective_cap_usd": eff_cap,
                "block_mode": bmode,
                "block_price_usd": bprice,
                "eligible_to_fund": len(reasons) == 0,
                "exclusion_reasons": reasons,
            }

        return {
            "scope_ids": scope_ids,
            "deliv_ids": deliv_ids,
            "ab_rows": ab_rows,
            "vs_rows": vs_rows,
            "placements": placements,
            "valid_source_ids": valid_source_ids,
            "shared_cap": _eval_parse_shared_cap(req["question"], as_of),
        }


def _verify_case_independently(
    *,
    req: dict[str, Any],
    row: dict[str, str],
    gt: dict[str, Any],
    trace_path: Path,
    is_offline_mode: bool,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Verify JSON schema, independent SQL numeric accuracy, caps, shared caps, citations, and requirement warnings."""
    errors: list[str] = []
    warnings: list[str] = []
    parsed: dict[str, Any] = {}

    for col in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        raw_cell = row[col]
        if "\n" in raw_cell or "\r" in raw_cell:
            errors.append(f"{col} contains newlines")
        try:
            parsed[col] = json.loads(raw_cell)
        except json.JSONDecodeError as exc:
            errors.append(f"{col} invalid JSON: {exc}")
            parsed[col] = []

    # 1. Trace retrieval check
    if not trace_path.exists():
        errors.append("missing trace file")
    else:
        tr = json.loads(trace_path.read_text(encoding="utf-8"))
        if tr.get("as_of") != req["as_of"]:
            errors.append("as_of mismatch in trace")
        if set(tr.get("retrieval", {}).get("scope_ids", [])) != set(gt["scope_ids"]):
            errors.append("scope_ids mismatch in trace")
        if set(tr.get("retrieval", {}).get("delivery_ids", [])) != set(gt["deliv_ids"]):
            errors.append("delivery_ids mismatch in trace")

    # 2. Independent SQL numeric check of decision_metrics_json
    placements = gt["placements"]
    for dm in parsed["decision_metrics_json"]:
        aid = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        p_truth = placements.get((sid, aid))
        if not p_truth:
            errors.append(f"unmatched decision_metric {(aid, sid)}")
            continue
        if "spend_usd" in dm and abs(float(dm["spend_usd"]) - p_truth["spend_usd"]) > 0.02:
            errors.append(f"spend_usd mismatch on {(aid, sid)}: {dm['spend_usd']} vs {p_truth['spend_usd']}")
        if "qualifying_outcomes" in dm and dm["qualifying_outcomes"] != p_truth["qualifying_outcomes"]:
            errors.append(
                f"qualifying_outcomes mismatch on {(aid, sid)}: {dm['qualifying_outcomes']} vs {p_truth['qualifying_outcomes']}"
            )
        p = dm.get("primary") or {}
        if p.get("status") != p_truth["primary_status"]:
            errors.append(f"primary status mismatch on {(aid, sid)}: {p.get('status')} vs {p_truth['primary_status']}")
        if (p.get("value") is None) != (p_truth["primary_value"] is None) or (
            p.get("value") is not None
            and p_truth["primary_value"] is not None
            and abs(float(p["value"]) - float(p_truth["primary_value"])) > 0.02
        ):
            errors.append(f"primary value mismatch on {(aid, sid)}: {p.get('value')} vs {p_truth['primary_value']}")

        s = dm.get("secondary") or {}
        if s.get("status") != p_truth["secondary_status"]:
            errors.append(f"secondary status mismatch on {(aid, sid)}: {s.get('status')} vs {p_truth['secondary_status']}")
        if s.get("meets_limit") != p_truth["meets_limit"]:
            errors.append(f"meets_limit mismatch on {(aid, sid)}: {s.get('meets_limit')} vs {p_truth['meets_limit']}")
        if (s.get("value") is None) != (p_truth["secondary_value_pct"] is None) or (
            s.get("value") is not None
            and p_truth["secondary_value_pct"] is not None
            and abs(float(s["value"]) - float(p_truth["secondary_value_pct"])) > 0.02
        ):
            errors.append(f"secondary value mismatch on {(aid, sid)}: {s.get('value')} vs {p_truth['secondary_value_pct']}")
        if "numerator" in s and s["numerator"] != p_truth["secondary_numerator"]:
            errors.append(f"secondary numerator mismatch on {(aid, sid)}")
        if "denominator" in s and s["denominator"] != p_truth["secondary_denominator"]:
            errors.append(f"secondary denominator mismatch on {(aid, sid)}")

    # 3. Independent budget, eligibility, scope cap, ad cap, and shared cap check
    allocs = parsed["allocations_json"]
    try:
        unalloc = float(row["unallocated_budget_usd"])
    except (TypeError, ValueError):
        errors.append("invalid unallocated_budget_usd")
        unalloc = -1.0

    total_alloc = sum(float(a["allocation_usd"]) for a in allocs)
    if abs((total_alloc + unalloc) - req["budget_usd"]) > 1e-4:
        errors.append(f"Budget mismatch: {total_alloc} + {unalloc} != {req['budget_usd']}")

    scope_spend: dict[str, float] = {}
    ad_scope_spend: dict[tuple[str, str], float] = {}
    for a in allocs:
        aid = a["ad_variant_id"]
        sid = (a.get("scope") or {}).get("scope_id")
        amt = float(a["allocation_usd"])
        if amt <= 0:
            errors.append(f"Non-positive allocation {amt} for {(aid, sid)}")
        pt = placements.get((sid, aid))
        if not pt:
            errors.append(f"Allocation {(aid, sid)} not in SQL placements")
            continue
        if not pt["eligible_to_fund"]:
            errors.append(f"Ineligible allocation {(aid, sid)}: {pt['exclusion_reasons']}")
        lim = pt["active_limit"]
        if lim and lim["max_spend_usd"] is not None and amt > float(lim["max_spend_usd"]) + 1e-4:
            errors.append(f"Allocation {amt} exceeds ad_limit {lim['max_spend_usd']} for {(aid, sid)}")
        scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
        ad_scope_spend[(sid, aid)] = ad_scope_spend.get((sid, aid), 0.0) + amt
        if pt["scope"]["max_spend_usd"] is not None and scope_spend[sid] > float(pt["scope"]["max_spend_usd"]) + 1e-4:
            errors.append(f"Scope spend {scope_spend[sid]} exceeds max_spend_usd {pt['scope']['max_spend_usd']} for {sid}")

    shared_cap = gt["shared_cap"]
    if shared_cap:
        s_ids = set(shared_cap["ad_ids"])
        shared_spend = sum(float(a["allocation_usd"]) for a in allocs if a["ad_variant_id"] in s_ids)
        if shared_spend > float(shared_cap["max_spend_usd"]) + 1e-4:
            errors.append(f"Shared spend {shared_spend} exceeds shared cap {shared_cap['max_spend_usd']} for {sorted(s_ids)}")

    # Check no eligible uncapped room was wasted in non-block mode
    is_block_case = any(pt["eligible_to_fund"] and pt["block_mode"] is not None for pt in placements.values())
    if not is_block_case and unalloc > 1e-4:
        shared_rem = (
            float(shared_cap["max_spend_usd"]) - sum(float(a["allocation_usd"]) for a in allocs if a["ad_variant_id"] in set(shared_cap["ad_ids"]))
            if shared_cap
            else None
        )
        for (sid, aid), pt in placements.items():
            if not pt["eligible_to_fund"]:
                continue
            sc_cap = float(pt["scope"]["max_spend_usd"]) if pt["scope"]["max_spend_usd"] is not None else req["budget_usd"]
            ad_cap = float(pt["active_limit"]["max_spend_usd"]) if (pt["active_limit"] and pt["active_limit"]["max_spend_usd"] is not None) else req["budget_usd"]
            room_scope = sc_cap - scope_spend.get(sid, 0.0)
            room_ad = ad_cap - ad_scope_spend.get((sid, aid), 0.0)
            room = min(unalloc, room_scope, room_ad)
            if shared_rem is not None and aid in set(shared_cap["ad_ids"]):
                room = min(room, shared_rem)
            if room > 1e-2:
                errors.append(f"Under-allocated eligible room (${room:.2f}) available on {(aid, sid)}")

    # 4. Schema & source_id grounding checks
    valid_ids = gt["valid_source_ids"]
    cr_list = parsed["creative_recommendations_json"]
    if not isinstance(cr_list, list):
        errors.append("creative_recommendations_json must be a list")
    else:
        for i, item in enumerate(cr_list):
            if not isinstance(item, dict) or not item.get("element") or not item.get("proposed_change") or "ad_variant_id" not in item:
                errors.append(f"creative_recommendations[{i}] invalid schema")
            elif item.get("source_id") and item["source_id"] not in valid_ids:
                errors.append(f"creative_recommendations[{i}] unknown source_id '{item['source_id']}'")

    cp_list = parsed["comparisons_json"]
    if not isinstance(cp_list, list):
        errors.append("comparisons_json must be a list")
    else:
        for i, comp in enumerate(cp_list):
            if not isinstance(comp, dict) or comp.get("status") not in ("analyzed", "proposed"):
                errors.append(f"comparisons[{i}] invalid status")
                continue
            for lf in ("arms", "varied", "held_fixed"):
                if not isinstance(comp.get(lf), list) or not comp[lf]:
                    errors.append(f"comparisons[{i}].{lf} must be a non-empty list")
            if comp["status"] == "analyzed":
                cid = comp.get("comparison_id")
                if not cid or cid not in valid_ids:
                    errors.append(f"comparisons[{i}] unknown comparison_id '{cid}'")
                if not comp.get("finding"):
                    errors.append(f"comparisons[{i}] missing finding")
            else:
                if comp.get("comparison_id") is not None:
                    errors.append(f"comparisons[{i}] proposed comparison_id must be null")
                if not comp.get("decision_rule"):
                    errors.append(f"comparisons[{i}] missing decision_rule")
                if "estimated_cost_usd" in comp and "fits_budget" in comp:
                    est = float(comp["estimated_cost_usd"])
                    avail = float(comp.get("available_for_test_usd", unalloc))
                    if bool(comp["fits_budget"]) != (est <= avail + 1e-6):
                        errors.append(f"comparisons[{i}] fits_budget contradicts cost={est} vs avail={avail}")

    ev_refs = parsed["evidence_refs_json"]
    if not isinstance(ev_refs, list) or not ev_refs:
        errors.append("evidence_refs_json must be a non-empty list")
    else:
        for i, ref in enumerate(ev_refs):
            if not isinstance(ref, dict) or not ref.get("source_id") or not ref.get("detail"):
                errors.append(f"evidence_refs[{i}] invalid schema")
            elif ref["source_id"] not in valid_ids:
                errors.append(f"evidence_refs[{i}] unknown source_id '{ref['source_id']}'")

    if not isinstance(row["rationale"], str) or not row["rationale"].strip():
        errors.append("rationale must be non-empty")

    # Guard against fabricated vision claims in offline mode
    if is_offline_mode:
        combined_text = (row["rationale"] + " " + json.dumps(cr_list, ensure_ascii=False)).lower()
        if "vision inspection:" in combined_text or "visually inspected with vision model" in combined_text:
            errors.append("offline_deterministic output claims vision-model inspection")

    # 5. Requirement warnings (Item 9: A/B coverage, creative recommendation, test proposal)
    expected_ab_ids = {ab["comparison_id"] for ab in gt["ab_rows"]}
    reported_ab_ids = {c.get("comparison_id") for c in cp_list if isinstance(c, dict) and c.get("status") == "analyzed"}
    if expected_ab_ids and not expected_ab_ids.issubset(reported_ab_ids):
        warnings.append(f"missing analyzed comparison(s): {sorted(expected_ab_ids - reported_ab_ids)}")

    req_creative, req_test = _eval_required_outputs(req, gt["ab_rows"], gt["vs_rows"], placements)
    if req_creative and not cr_list:
        warnings.append("missing creative recommendation required by request")
    has_proposed = any(isinstance(c, dict) and c.get("status") == "proposed" for c in cp_list)
    if req_test and not has_proposed:
        warnings.append("missing proposed A/B test required by request")

    return errors, warnings, parsed


def evaluate_full_run(
    *,
    requests_csv: Path,
    output_csv: Path,
    traces_dir: Path,
    eval_md_path: Path,
    usage_md_path: Path,
) -> int:
    if not output_csv.exists():
        print(f"ERROR: Missing output CSV at {output_csv}", file=sys.stderr)
        return 2

    raw_bytes = output_csv.read_bytes()
    uses_lf = b"\r\n" not in raw_bytes

    reqs = _load_requests_raw(requests_csv)
    with output_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header_ok = list(reader.fieldnames or []) == OUTPUT_CSV_COLUMNS
        rows_by_id = {r["case_id"]: r for r in reader}

    usage_json_path = traces_dir / "run_usage.json"
    usage_data: dict[str, Any] = {}
    if usage_json_path.exists():
        usage_data = json.loads(usage_json_path.read_text(encoding="utf-8"))
    exec_mode = usage_data.get("execution_mode", "offline_deterministic")
    is_offline_mode = exec_mode == "offline_deterministic"

    brief_paths = _load_brief_paths()
    verifier = IndependentSQLVerifier()
    verdicts: list[dict[str, Any]] = []
    pass_cnt = 0
    warn_cnt = 0
    fail_cnt = 0

    try:
        for req in reqs:
            cid = req["case_id"]
            row = rows_by_id.get(cid)
            trace_path = traces_dir / f"{cid}.json"
            if not row:
                fail_cnt += 1
                verdicts.append(
                    {
                        "case_id": cid,
                        "verdict": "FAIL",
                        "evidence": "MISSING",
                        "reasoning": "MISSING",
                        "decision": "MISSING",
                        "notes": "Row missing from output.csv.",
                    }
                )
                continue

            gt = verifier.build_ground_truth(req, brief_paths)
            errs, warns, parsed = _verify_case_independently(
                req=req,
                row=row,
                gt=gt,
                trace_path=trace_path,
                is_offline_mode=is_offline_mode,
            )

            ev_ok = not any(
                k in e for e in errs for k in ("trace", "as_of", "evidence_refs", "source_id")
            )
            rs_ok = not any(
                k in e
                for e in errs
                for k in ("mismatch on", "unmatched", "comparisons", "creative", "fits_budget", "rationale", "vision")
            )
            dc_ok = not any(
                k in e
                for e in errs
                for k in ("Budget", "Allocation", "Ineligible", "exceeds", "Shared spend", "Under-allocated", "unallocated_budget_usd", "Non-positive")
            )

            if errs:
                verdict = "FAIL"
                fail_cnt += 1
                notes = "; ".join(errs + ([f"Warnings: {'; '.join(warns)}"] if warns else []))
            elif warns:
                verdict = "WARN"
                warn_cnt += 1
                notes = "; ".join(warns)
            else:
                verdict = "PASS"
                pass_cnt += 1
                alloc_sum = sum(float(a["allocation_usd"]) for a in parsed["allocations_json"])
                notes = (
                    f"Independent SQL verified {len(gt['scope_ids'])} scopes, {len(gt['deliv_ids'])} deliveries <= {req['as_of']}; "
                    f"allocated ${alloc_sum:g} / ${req['budget_usd']:g}."
                )

            verdicts.append(
                {
                    "case_id": cid,
                    "verdict": verdict,
                    "evidence": "PASS" if ev_ok else "FAIL",
                    "reasoning": "PASS" if rs_ok else "FAIL",
                    "decision": "PASS" if dc_ok else "FAIL",
                    "notes": notes,
                }
            )
    finally:
        verifier.close()

    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Report — Scored Full Run",
        "",
        f"- **Evaluator Mode:** Independent SQLite verification (zero reuse of agent engine calculations)",
        f"- **Execution Mode:** `{exec_mode}`",
        f"- **Scored Requests:** {len(reqs)}",
        f"- **Output CSV:** `{output_csv.name}` (header_ok={header_ok}, lf_only={uses_lf}, rows={len(rows_by_id)})",
        f"- **Summary:** PASS={pass_cnt}, WARN={warn_cnt}, FAIL={fail_cnt}",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        safe_notes = v["notes"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {v['case_id']} | {v['verdict']} | {v['evidence']} | {v['reasoning']} | {v['decision']} | {safe_notes} |"
        )
    eval_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if usage_data:
        u = usage_data
        by_model = u.get("by_model", [])
        u_lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Execution Mode:** `{u.get('execution_mode', 'offline_deterministic')}`",
            f"- **Provider / Engine:** `{u.get('provider', 'offline')}` / `{u.get('model', 'offline-deterministic')}`",
            f"- **Requests in Run:** {u['num_requests']}",
            f"- **Total Model Calls:** {u['total_calls']}",
            f"- **Total Input Tokens:** {u['total_input_tokens']:,}",
            f"- **Total Output Tokens:** {u['total_output_tokens']:,}",
            f"- **Total Tokens:** {u['total_tokens']:,}",
            f"- **Average Tokens per Request:** {u['avg_tokens_per_request']:,.2f}",
            f"- **Estimated Total Cost (USD):** ${u['total_estimated_cost_usd']:.6f}",
            f"- **Estimated Cost per Request (USD):** ${u['avg_cost_per_request_usd']:.6f}",
            f"- **Local Media Assets Inspected & Cached (`cv2` technical metadata only):** {u.get('media_assets_cached', 0)}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        if by_model:
            for b in by_model:
                u_lines.append(
                    f"| {b['provider']} | {b['model']} | {b['calls']} | {b['input_tokens']:,} | {b['output_tokens']:,} | {b['total_tokens']:,} | ${b['estimated_cost_usd']:.6f} |"
                )
        else:
            u_lines.append(
                f"| {u.get('provider', 'offline')} | {u.get('model', 'offline-deterministic')} | 0 | 0 | 0 | 0 | $0.000000 |"
            )
            u_lines.extend(
                [
                    "",
                    "> **Note:** This run executed in pure **offline deterministic mode** with no external LLM API calls. Token counts and API costs are genuinely zero. Local OpenCV inspection recorded technical image/video properties only (no vision-model semantic understanding was performed).",
                ]
            )
        usage_md_path.write_text("\n".join(u_lines) + "\n", encoding="utf-8")
    else:
        print(f"WARNING: Missing {usage_json_path}; usage_report.md not written.", file=sys.stderr)

    print(f"Evaluation complete: PASS={pass_cnt}, WARN={warn_cnt}, FAIL={fail_cnt}")
    return 0 if fail_cnt == 0 and header_ok and uses_lf and len(rows_by_id) == len(reqs) else 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate full scored run independently and generate evaluation reports.")
    p.add_argument("--requests", type=Path, default=MARKETING_REQUESTS_CSV)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    p.add_argument("--traces-dir", type=Path, default=TRACES_DIR)
    p.add_argument("--eval-md", type=Path, default=EVALUATION_MD)
    p.add_argument("--usage-md", type=Path, default=USAGE_REPORT_MD)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        evaluate_full_run(
            requests_csv=args.requests,
            output_csv=args.output,
            traces_dir=args.traces_dir,
            eval_md_path=args.eval_md,
            usage_md_path=args.usage_md,
        )
    )
