"""Completed A/B test aggregation and proposed test feasibility checks."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from data.db import DatasetRepository, MarketingRequest
from engine.metrics import (
    check_secondary_limit,
    parse_ad_contributions_from_question,
    parse_contribution_from_limit_reason,
)


def _check_assignment_pooling(methods: list[str]) -> tuple[bool, list[str]]:
    """Inspect assignment_method descriptions for roster contamination or non-equivalent pooling."""
    joined = " ".join(m for m in methods if m).lower()
    warnings: list[str] = []
    if any(k in joined for k in ("audience expansion", "replenished", "never used the first-install", "paced to the high-intent")):
        warnings.append("audience expansion / post-assignment pacing breaks randomized pooling across blocks")
    if any(k in joined for k in ("unlinked roster", "cannot be joined", "do not share the first-install")):
        warnings.append("unlinked retry roster cannot be joined to the original randomized subject keys")
    if any(k in joined for k in ("household overlap", "cannot clear household overlap", "additional device assignment")):
        warnings.append("legacy CRM refill introduced unresolved household overlap across arms")
    return (len(warnings) == 0), warnings


def summarize_ab_tests(
    repo: DatasetRepository,
    req: MarketingRequest,
    case_delivery_ids: list[str],
    ads_by_id: dict[str, dict[str, Any]],
    active_limits: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate completed A/B comparisons touching this case's deliveries as of cutoff."""
    raw_rows = repo.get_ab_tests_for_deliveries(case_delivery_ids, req.as_of)
    if not raw_rows:
        return []

    all_deliv_ids = sorted({r["delivery_id"] for r in raw_rows})
    deliveries = {d["delivery_id"]: d for d in repo.get_deliveries_by_ids(all_deliv_ids, req.as_of)}
    outcomes = {}
    for rep in repo.get_outcome_reports(all_deliv_ids, req.as_of):
        if rep["stage"] == "outcome" and rep["event"] == req.success_event:
            outcomes[rep["delivery_id"]] = rep
    secondaries = {}
    for rep in repo.get_secondary_reports(all_deliv_ids, req.as_of):
        if rep["metric"] == req.secondary_metric:
            secondaries[rep["delivery_id"]] = rep

    question_contribs = parse_ad_contributions_from_question(req.question, as_of=req.as_of)
    incentive = req.incentive_cost_usd or 0.0
    limits_by_ad: dict[str, list[dict[str, Any]]] = {}
    if active_limits:
        for (_sid, aid), lim in active_limits.items():
            limits_by_ad.setdefault(aid, []).append(lim)

    by_comp: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in raw_rows:
        by_comp.setdefault(r["comparison_id"], {}).setdefault(r["arm_id"], []).append(r)

    summaries: list[dict[str, Any]] = []
    for comp_id, arms_map in sorted(by_comp.items()):
        arm_summaries: list[dict[str, Any]] = []
        all_methods: list[str] = []
        for arm_id, rows in sorted(arms_map.items()):
            d_ids = [r["delivery_id"] for r in rows]
            spend = 0.0
            out_cnt = 0
            out_pending = False
            sec_num = 0
            sec_den = 0
            sec_pending = False
            sec_has = False
            ad_ids: set[str] = set()
            scope_ids: set[str] = set()
            for did in d_ids:
                d = deliveries.get(did)
                if d:
                    spend += float(d["spend_usd"])
                    ad_ids.add(d["ad_id"])
                    scope_ids.add(d["scope_id"])
                orow = outcomes.get(did)
                if orow:
                    if orow["count"] is None:
                        out_pending = True
                    else:
                        out_cnt += int(orow["count"])
                srow = secondaries.get(did)
                if srow:
                    sec_has = True
                    if srow["numerator"] is None or srow["denominator"] is None:
                        sec_pending = True
                    else:
                        sec_num += int(srow["numerator"])
                        sec_den += int(srow["denominator"])

            cpo = round(spend / out_cnt, 2) if (not out_pending and out_cnt > 0) else None
            sec_pct = round(100.0 * sec_num / sec_den, 2) if (sec_has and not sec_pending and sec_den > 0) else None
            meets = check_secondary_limit(sec_pct, req.secondary_operator, req.secondary_limit_pct)

            # Resolve unit net value for objective == "net_value"
            net_unit_val: float | None = None
            net_val_usd: float | None = None
            for aid in sorted(ad_ids):
                lim_contrib = None
                if active_limits:
                    for sid in sorted(scope_ids):
                        lim = active_limits.get((sid, aid))
                        if lim:
                            lim_contrib = parse_contribution_from_limit_reason(lim.get("reason", ""))
                            if lim_contrib is not None:
                                break
                gross = (
                    lim_contrib
                    if lim_contrib is not None
                    else question_contribs.get(aid, req.outcome_value_usd)
                )
                if gross is not None:
                    net_unit_val = gross - incentive
                    break
            if net_unit_val is None and req.outcome_value_usd is not None:
                net_unit_val = req.outcome_value_usd - incentive

            if not out_pending and net_unit_val is not None:
                net_val_usd = round(out_cnt * net_unit_val - spend, 2)

            if req.objective == "net_value":
                primary_name = "net_value"
                primary_val: float | int | None = net_val_usd
                primary_unit = "USD"
            elif req.objective == "max_confirmed_outcomes":
                primary_name = "max_confirmed_outcomes"
                primary_val = None if out_pending else out_cnt
                primary_unit = "count"
            else:
                primary_name = "cost_per_outcome"
                primary_val = cpo
                primary_unit = "USD"

            arm_methods = [r["assignment_method"] for r in rows]
            all_methods.extend(arm_methods)
            arm_ads = [ads_by_id[aid] for aid in sorted(ad_ids) if aid in ads_by_id]

            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "delivery_ids": d_ids,
                    "ad_ids": sorted(ad_ids),
                    "ad_copies": [a.get("ad_copy") or "" for a in arm_ads],
                    "ctas": [a.get("cta") or "" for a in arm_ads],
                    "media_paths": [a.get("media_path") or "" for a in arm_ads],
                    "spend_usd": round(spend, 2),
                    "qualifying_outcomes": None if out_pending else out_cnt,
                    "cost_per_outcome": cpo,
                    "net_unit_value_usd": round(net_unit_val, 2) if net_unit_val is not None else None,
                    "net_value_usd": net_val_usd,
                    "primary_metric_name": primary_name,
                    "primary_value": primary_val,
                    "primary_unit": primary_unit,
                    "secondary_numerator": None if (not sec_has or sec_pending) else sec_num,
                    "secondary_denominator": None if (not sec_has or sec_pending) else sec_den,
                    "secondary_value_pct": sec_pct,
                    "meets_limit": meets,
                    "assignment_method": rows[0]["assignment_method"],
                    "changed_element": rows[0]["changed_element"],
                    "held_fixed": rows[0]["held_fixed"],
                    "reported_on": rows[0]["reported_on"],
                }
            )
        pooling_valid, assignment_warnings = _check_assignment_pooling(all_methods)
        summaries.append(
            {
                "comparison_id": comp_id,
                "arms": arm_summaries,
                "pooling_valid": pooling_valid,
                "assignment_warnings": assignment_warnings,
            }
        )
    return summaries


def compute_video_segments_summary(
    repo: DatasetRepository,
    case_delivery_ids: list[str],
    deliveries_by_id: dict[str, dict[str, Any]],
    as_of: str,
) -> list[dict[str, Any]]:
    """Summarize video_segment_metrics with MM:SS formatting and CTA rate per 100 playbacks."""
    rows = repo.get_video_segments(case_delivery_ids, as_of)
    out: list[dict[str, Any]] = []
    for r in rows:
        start_s = r["segment_start_ms"] / 1000.0
        end_s = r["segment_end_ms"] / 1000.0
        starts = int(r["playbacks_at_start"])
        ends = int(r["playbacks_at_end"])
        cta_clicks = int(r["cta_clicks"]) if r["cta_clicks"] is not None else 0
        d = deliveries_by_id.get(r["delivery_id"], {})
        out.append(
            {
                "segment_report_id": r["segment_report_id"],
                "delivery_id": r["delivery_id"],
                "ad_id": d.get("ad_id"),
                "scope_id": d.get("scope_id"),
                "timestamp_range": f"{_fmt_ts(start_s)}–{_fmt_ts(end_s)}",
                "segment_start_ms": r["segment_start_ms"],
                "segment_end_ms": r["segment_end_ms"],
                "playbacks_at_start": starts,
                "playbacks_at_end": ends,
                "retention_pct": round(100.0 * ends / starts, 2) if starts > 0 else None,
                "cta_clicks": r["cta_clicks"],
                "cta_clicks_per_100_starts": round(100.0 * cta_clicks / starts, 2) if starts > 0 else None,
                "reported_on": r["reported_on"],
            }
        )
    return out


def _fmt_ts(seconds: float) -> str:
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def extract_test_pricing_hints(
    question: str,
    limit_reasons: list[str] | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Extract per-arm test budgets, setup fees, pacing, and start dates from request and active ad_limits."""
    combined = " ".join([question] + (limit_reasons or []))
    hints: dict[str, Any] = {}

    m_arm = re.search(
        r"(?:media\s+(?:floor\s+)?is\s+)?\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+)?(?:for\s+)?(?:each|per)\s+arm",
        combined,
        flags=re.IGNORECASE,
    )
    if not m_arm:
        m_arm = re.search(r"\$(\d+(?:\.\d+)?)-per-arm", combined, flags=re.IGNORECASE)
    if m_arm:
        hints["per_arm_usd"] = float(m_arm.group(1))

    m_fee = re.search(
        r"one-time\s+\$(\d+(?:\.\d+)?)\s*(?:setup|production)?\s*fee",
        combined,
        flags=re.IGNORECASE,
    )
    if not m_fee:
        m_fee = re.search(
            r"(?:one-time|setup|production)\s+(?:fee|is)\s+(?:of\s+)?\$(\d+(?:\.\d+)?)",
            combined,
            flags=re.IGNORECASE,
        )
    if not m_fee:
        m_fee = re.search(r"setup\s+is\s+\$(\d+(?:\.\d+)?)\s+once", combined, flags=re.IGNORECASE)
    if m_fee:
        hints["one_time_fee_usd"] = float(m_fee.group(1))
    elif "no setup charge" in combined.lower() or "no setup fee" in combined.lower():
        hints["one_time_fee_usd"] = 0.0

    if "per_arm_usd" in hints:
        fee = hints.get("one_time_fee_usd", 0.0)
        est = 2.0 * hints["per_arm_usd"] + fee
        hints["estimated_cost_usd"] = int(est) if abs(est - round(est)) < 1e-6 else round(est, 2)

    # Extract sample-size pacing & review delay when specified (e.g. ad_limits test slot notes)
    m_need = re.search(r"(?:book|takes|need(?:s)?)\s+(\d+)\s+(?:distinct|unique)?\s*eligible\s+(?:recipients|people|users)", combined, flags=re.IGNORECASE)
    m_daily = re.search(r"(?:assigned|assign)\s+(\d+)\s+per\s+arm\s+(?:per|each)\s+day", combined, flags=re.IGNORECASE)
    m_review = re.search(r"Allow\s+(two|three|four|five|\d+)\s+days?\s+after\s+delivery", combined, flags=re.IGNORECASE)
    word_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    if m_need and m_daily:
        needed = int(m_need.group(1))
        daily = max(1, int(m_daily.group(1)))
        delivery_days = (needed + daily - 1) // daily
        hints["delivery_days"] = delivery_days
        hints["required_per_arm"] = needed
    if m_review:
        rw = m_review.group(1).lower()
        hints["review_days"] = word_num.get(rw, int(rw) if rw.isdigit() else 2)

    # Extract explicit start date if mentioned (ISO or Month Day)
    m_iso_start = re.search(r"begins?\s+(\d{4}-\d{2}-\d{2})", combined, flags=re.IGNORECASE)
    if m_iso_start:
        hints["test_start_date"] = m_iso_start.group(1)
    elif as_of:
        m_md = re.search(r"test\s+slot\s+is\s+([A-Z][a-z]+\s+\d{1,2})", combined)
        if m_md:
            year = as_of[:4]
            try:
                dt = datetime.strptime(f"{m_md.group(1)} {year}", "%B %d %Y").date()
                hints["test_start_date"] = dt.isoformat()
            except ValueError:
                pass
    return hints


def days_between(start_iso: str, end_iso: str) -> int:
    d1 = datetime.strptime(start_iso, "%Y-%m-%d").date()
    d2 = datetime.strptime(end_iso, "%Y-%m-%d").date()
    return (d2 - d1).days
