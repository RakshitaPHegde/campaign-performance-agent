"""Exact metric calculations, temporal status checks, and contribution parsing."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from data.db import MarketingRequest


@dataclass
class PlacementEvaluation:
    """Computed metrics and eligibility status for one (ad_id, scope_id) pair."""

    ad_id: str
    ad_source: str
    brand: str
    ad_copy: str
    cta: str
    media_path: str
    scope: dict[str, Any]
    deliveries: list[dict[str, Any]]
    spend_usd: float
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    qualifying_outcomes: int | None
    outcome_status: str  # confirmed | pending | unavailable
    outcome_report_ids: list[str]
    outcome_settles_on: str | None
    funnel_events: dict[str, int]
    secondary_numerator: int | None
    secondary_denominator: int | None
    secondary_value_pct: float | None
    secondary_status: str  # confirmed | pending | unavailable
    secondary_report_ids: list[str]
    secondary_settles_on: str | None
    secondary_window_days: int | None
    meets_secondary_limit: bool | None
    primary_metric_name: str
    primary_value: float | None
    primary_unit: str
    primary_status: str
    net_unit_value_usd: float | None
    efficiency_per_dollar: float | None
    active_ad_limit: dict[str, Any] | None
    effective_cap_usd: float | None
    block_mode: str | None  # None | 'indivisible_block' | 'full_budget_alt'
    block_price_usd: float | None
    projected_outcomes: int | None
    projected_net_value_usd: float | None
    eligible_to_fund: bool
    exclusion_reasons: list[str] = field(default_factory=list)


def parse_ad_contributions_from_question(question: str, as_of: str | None = None) -> dict[str, float]:
    """Extract per-ad signed contribution values from the request text, respecting effective dates <= as_of."""
    dated_candidates: dict[str, list[tuple[str, float]]] = {}
    undated_candidates: dict[str, float] = {}

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", question) if s.strip()]
    for sent in sentences:
        sent_low = sent.lower()
        if "not approved" in sent_low or "next-cycle" in sent_low or "next cycle" in sent_low:
            continue

        # Check if this sentence specifies an effective/published date for contribution terms.
        dates_in_sent = re.findall(r"(?:effective|published(?:\s+and\s+effective)?)\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})", sent, flags=re.IGNORECASE)
        if not dates_in_sent and "contribution" in sent_low:
            dates_in_sent = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", sent)

        eff_date: str | None = max(dates_in_sent) if dates_in_sent else None
        if eff_date is not None and as_of is not None and eff_date > as_of:
            # Future contribution revision is not yet eligible at cutoff.
            continue

        found_in_sent: dict[str, float] = {}
        # Pattern 1: "$22 per qualifying unit for ad_X" or "$25 for ad_Y"
        for m in re.finditer(
            r"\$(\d+(?:\.\d+)?)\s*(?:per\s+[a-z\s-]+?)?\s+for\s+(ad_\d+)",
            sent,
            flags=re.IGNORECASE,
        ):
            found_in_sent[m.group(2)] = float(m.group(1))
        # Pattern 2: "ad_X: $22" or "ad_X at $22"
        for m in re.finditer(
            r"(ad_\d+)\s*(?::|is|at|=)\s*\$(\d+(?:\.\d+)?)",
            sent,
            flags=re.IGNORECASE,
        ):
            found_in_sent.setdefault(m.group(1), float(m.group(2)))

        for ad_id, val in found_in_sent.items():
            if eff_date is not None:
                dated_candidates.setdefault(ad_id, []).append((eff_date, val))
            else:
                undated_candidates.setdefault(ad_id, val)

    results: dict[str, float] = dict(undated_candidates)
    for ad_id, pairs in dated_candidates.items():
        pairs.sort(key=lambda x: x[0], reverse=True)
        results[ad_id] = pairs[0][1]
    return results


def parse_contribution_from_limit_reason(reason: str) -> float | None:
    """Extract per-order contribution from an active ad_limits.reason string."""
    r_low = reason.lower()
    if "not approved" in r_low or "next-cycle" in r_low or "next cycle" in r_low:
        return None
    m = re.search(
        r"Contribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)\s*(?:per\s+qualifying|before\s+incentive)?",
        reason,
        flags=re.IGNORECASE,
    )
    return float(m.group(1)) if m else None


def check_secondary_limit(value_pct: float | None, operator: str, limit_pct: float) -> bool | None:
    """Evaluate secondary metric against limit using inclusive comparison."""
    if value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= limit_pct + 1e-9
    if operator == ">=":
        return value_pct >= limit_pct - 1e-9
    raise ValueError(f"Unsupported secondary_operator: {operator}")


def detect_block_mode(question: str, active_limit: dict[str, Any] | None) -> str | None:
    """Detect whether the request/limit specifies an indivisible block or full-budget alternative."""
    q_low = question.lower()
    reason_low = (active_limit.get("reason") or "").lower() if active_limit else ""
    if "full-budget alternative" in q_low or "full budget alternative" in q_low:
        return "full_budget_alt"
    if "full $" in reason_low and "booking" in reason_low:
        return "full_budget_alt"
    if "no partial block" in q_low or "indivisible booking" in reason_low or "no partial placement" in reason_low:
        return "indivisible_block"
    return None


def evaluate_placements(
    req: MarketingRequest,
    scopes: list[dict[str, Any]],
    ads_by_id: dict[str, dict[str, Any]],
    deliveries: list[dict[str, Any]],
    outcome_reports: list[dict[str, Any]],
    secondary_reports: list[dict[str, Any]],
    active_limits: dict[tuple[str, str], dict[str, Any]],
) -> list[PlacementEvaluation]:
    """Compute exact metrics and eligibility for every (ad_id, scope_id) with deliveries."""
    scopes_by_id = {s["scope_id"]: s for s in scopes}
    out_by_deliv_event: dict[str, dict[str, dict[str, Any]]] = {}
    for rep in outcome_reports:
        out_by_deliv_event.setdefault(rep["delivery_id"], {})[rep["event"]] = rep

    sec_by_deliv_metric: dict[str, dict[str, dict[str, Any]]] = {}
    for rep in secondary_reports:
        sec_by_deliv_metric.setdefault(rep["delivery_id"], {})[rep["metric"]] = rep

    grouped_deliveries: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in deliveries:
        grouped_deliveries.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    question_contribs = parse_ad_contributions_from_question(req.question, as_of=req.as_of)
    incentive = req.incentive_cost_usd or 0.0

    evaluations: list[PlacementEvaluation] = []
    for (scope_id, ad_id), deliv_list in sorted(grouped_deliveries.items()):
        scope = scopes_by_id.get(scope_id)
        ad = ads_by_id.get(ad_id)
        if not scope or not ad:
            continue

        spend_usd = sum(float(d["spend_usd"]) for d in deliv_list)
        impressions = sum(int(d["impressions"]) for d in deliv_list)
        clicks = sum(int(d["clicks"]) for d in deliv_list)
        inter_vals = [int(d["interactions"]) for d in deliv_list if d["interactions"] is not None]
        interactions = sum(inter_vals) if inter_vals else None
        vs_vals = [int(d["video_starts"]) for d in deliv_list if d["video_starts"] is not None]
        video_starts = sum(vs_vals) if vs_vals else None

        # Aggregate qualifying outcome matching req.success_event and funnel events
        total_outcomes = 0
        has_outcome_row = False
        outcome_pending = False
        outcome_settles_on: str | None = None
        outcome_report_ids: list[str] = []
        funnel_events: dict[str, int] = {}

        for d in deliv_list:
            ev_map = out_by_deliv_event.get(d["delivery_id"], {})
            for ev_name, rep in ev_map.items():
                if rep["stage"] == "funnel" and rep["count"] is not None:
                    funnel_events[ev_name] = funnel_events.get(ev_name, 0) + int(rep["count"])
                elif rep["stage"] == "outcome" and ev_name == req.success_event:
                    has_outcome_row = True
                    outcome_report_ids.append(rep["report_id"])
                    if rep["count"] is None:
                        outcome_pending = True
                        if rep["settles_on"]:
                            outcome_settles_on = max(outcome_settles_on or "", rep["settles_on"])
                    else:
                        total_outcomes += int(rep["count"])

        if not has_outcome_row:
            outcome_status = "unavailable"
            qualifying_outcomes: int | None = None
        elif outcome_pending:
            outcome_status = "pending"
            qualifying_outcomes = None
        else:
            outcome_status = "confirmed"
            qualifying_outcomes = total_outcomes

        # Aggregate secondary metric matching req.secondary_metric
        sec_num = 0
        sec_den = 0
        has_sec_row = False
        sec_pending = False
        sec_settles_on: str | None = None
        sec_window_days: int | None = None
        sec_report_ids: list[str] = []

        for d in deliv_list:
            rep = sec_by_deliv_metric.get(d["delivery_id"], {}).get(req.secondary_metric)
            if rep:
                has_sec_row = True
                sec_report_ids.append(rep["report_id"])
                sec_window_days = int(rep["window_days"])
                if rep["numerator"] is None or rep["denominator"] is None:
                    sec_pending = True
                    if rep["settles_on"]:
                        sec_settles_on = max(sec_settles_on or "", rep["settles_on"])
                else:
                    sec_num += int(rep["numerator"])
                    sec_den += int(rep["denominator"])

        if not has_sec_row:
            secondary_status = "unavailable"
            secondary_value_pct: float | None = None
        elif sec_pending:
            secondary_status = "pending"
            secondary_value_pct = None
        elif sec_den == 0:
            secondary_status = "unavailable"
            secondary_value_pct = None
        else:
            secondary_status = "confirmed"
            secondary_value_pct = round(100.0 * sec_num / sec_den, 2)

        meets_limit = check_secondary_limit(
            secondary_value_pct, req.secondary_operator, req.secondary_limit_pct
        )

        # Resolve active limit and caps
        active_limit = active_limits.get((scope_id, ad_id))
        scope_cap = float(scope["max_spend_usd"]) if scope["max_spend_usd"] is not None else None
        ad_cap = (
            float(active_limit["max_spend_usd"])
            if active_limit and active_limit["max_spend_usd"] is not None
            else None
        )
        if scope_cap is not None and ad_cap is not None:
            effective_cap: float | None = min(scope_cap, ad_cap)
        elif scope_cap is not None:
            effective_cap = scope_cap
        else:
            effective_cap = ad_cap

        # Resolve unit contribution for net_value objective
        limit_contrib = parse_contribution_from_limit_reason(active_limit["reason"]) if active_limit else None
        gross_unit_val = (
            limit_contrib
            if limit_contrib is not None
            else question_contribs.get(ad_id, req.outcome_value_usd)
        )
        net_unit_val = (gross_unit_val - incentive) if gross_unit_val is not None else None

        # Primary metric computation
        block_mode = detect_block_mode(req.question, active_limit)
        block_price = ad_cap if block_mode else None
        projected_outcomes: int | None = None
        projected_net_value: float | None = None

        if req.objective == "cost_per_outcome":
            primary_name = "cost_per_outcome"
            primary_unit = "USD"
            if qualifying_outcomes is not None and qualifying_outcomes > 0:
                primary_value: float | None = round(spend_usd / qualifying_outcomes, 2)
                primary_status = "confirmed"
                efficiency = qualifying_outcomes / spend_usd if spend_usd > 0 else None
            elif outcome_status == "pending":
                primary_value = None
                primary_status = "pending"
                efficiency = None
            else:
                primary_value = None
                primary_status = "unavailable"
                efficiency = None

        elif req.objective == "net_value":
            primary_name = "net_value"
            primary_unit = "USD"
            if qualifying_outcomes is not None and net_unit_val is not None:
                primary_value = round(qualifying_outcomes * net_unit_val - spend_usd, 2)
                primary_status = "confirmed"
                efficiency = primary_value / spend_usd if spend_usd > 0 else None
                if block_mode and block_price is not None and spend_usd > 0:
                    projected_outcomes = math.floor(block_price * qualifying_outcomes / spend_usd)
                    projected_net_value = round(projected_outcomes * net_unit_val - block_price, 2)
            elif outcome_status == "pending":
                primary_value = None
                primary_status = "pending"
                efficiency = None
            else:
                primary_value = None
                primary_status = "unavailable"
                efficiency = None

        elif req.objective == "max_confirmed_outcomes":
            primary_name = "max_confirmed_outcomes"
            primary_unit = "count"
            if qualifying_outcomes is not None:
                primary_value = float(qualifying_outcomes)
                primary_status = "confirmed"
                efficiency = qualifying_outcomes / spend_usd if spend_usd > 0 else None
                if block_mode and block_price is not None and spend_usd > 0:
                    projected_outcomes = math.floor(block_price * qualifying_outcomes / spend_usd)
            elif outcome_status == "pending":
                primary_value = None
                primary_status = "pending"
                efficiency = None
            else:
                primary_value = None
                primary_status = "unavailable"
                efficiency = None
        else:
            raise ValueError(f"Unsupported objective: {req.objective}")

        # Eligibility gate
        reasons: list[str] = []
        if ad["ad_source"] != "campaign":
            reasons.append("peer_ad_not_bookable")
        if scope["eligible"] != 1:
            reasons.append("scope_ineligible")
        if outcome_status != "confirmed" or (qualifying_outcomes or 0) <= 0:
            reasons.append(f"outcome_{outcome_status}")
        if meets_limit is not True:
            reasons.append("secondary_failed_or_pending")
        if effective_cap is not None and effective_cap <= 0:
            reasons.append("zero_spend_cap")
        if active_limit and active_limit["remaining_capacity"] is not None and int(active_limit["remaining_capacity"]) <= 0:
            reasons.append("zero_remaining_capacity")
        if req.objective == "net_value":
            if block_mode == "full_budget_alt":
                if projected_net_value is None or projected_net_value <= 0:
                    reasons.append("non_positive_projected_net_value")
            elif primary_value is None or primary_value <= 0:
                reasons.append("non_positive_net_value")

        eligible_to_fund = len(reasons) == 0

        evaluations.append(
            PlacementEvaluation(
                ad_id=ad_id,
                ad_source=ad["ad_source"],
                brand=ad["brand"],
                ad_copy=ad.get("ad_copy") or "",
                cta=ad.get("cta") or "",
                media_path=ad.get("media_path") or "",
                scope=scope,
                deliveries=deliv_list,
                spend_usd=round(spend_usd, 2),
                impressions=impressions,
                clicks=clicks,
                interactions=interactions,
                video_starts=video_starts,
                qualifying_outcomes=qualifying_outcomes,
                outcome_status=outcome_status,
                outcome_report_ids=outcome_report_ids,
                outcome_settles_on=outcome_settles_on,
                funnel_events=funnel_events,
                secondary_numerator=sec_num if has_sec_row and not sec_pending else None,
                secondary_denominator=sec_den if has_sec_row else None,
                secondary_value_pct=secondary_value_pct,
                secondary_status=secondary_status,
                secondary_report_ids=sec_report_ids,
                secondary_settles_on=sec_settles_on,
                secondary_window_days=sec_window_days,
                meets_secondary_limit=meets_limit,
                primary_metric_name=primary_name,
                primary_value=primary_value,
                primary_unit=primary_unit,
                primary_status=primary_status,
                net_unit_value_usd=net_unit_val,
                efficiency_per_dollar=efficiency,
                active_ad_limit=active_limit,
                effective_cap_usd=effective_cap,
                block_mode=block_mode,
                block_price_usd=block_price,
                projected_outcomes=projected_outcomes,
                projected_net_value_usd=projected_net_value,
                eligible_to_fund=eligible_to_fund,
                exclusion_reasons=reasons,
            )
        )
    return evaluations
