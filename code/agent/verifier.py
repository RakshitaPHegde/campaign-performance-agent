"""Deterministic verifier for output schema, budget math, secondary constraints, and citations."""

from __future__ import annotations

import json
from typing import Any

from data.db import MarketingRequest
from engine.metrics import PlacementEvaluation
from engine.optimizer import parse_shared_ad_cap


def verify_case_output(
    *,
    req: MarketingRequest,
    allocations: list[dict[str, Any]],
    unallocated_budget_usd: float,
    decision_metrics: list[dict[str, Any]],
    creative_recommendations: Any,
    comparisons: Any,
    evidence_refs: Any,
    rationale: Any,
    evaluations: list[PlacementEvaluation],
    valid_source_ids: set[str],
) -> list[str]:
    """Return a list of validation error strings (empty if all checks pass)."""
    errors: list[str] = []

    # 1. Budget reconciliation
    total_alloc = sum(float(a["allocation_usd"]) for a in allocations)
    if abs((total_alloc + float(unallocated_budget_usd)) - float(req.budget_usd)) > 1e-4:
        errors.append(
            f"Budget mismatch: allocations ({total_alloc}) + unallocated ({unallocated_budget_usd}) != budget ({req.budget_usd})"
        )

    # 2. Allocation eligibility, secondary limits, and caps
    eval_map = {(e.ad_id, e.scope["scope_id"]): e for e in evaluations}
    scope_spend: dict[str, float] = {}
    for a in allocations:
        ad_id = a["ad_variant_id"]
        sid = a["scope"]["scope_id"]
        amt = float(a["allocation_usd"])
        if amt <= 0:
            errors.append(f"Non-positive allocation amount {amt} for {(ad_id, sid)}")
        ev = eval_map.get((ad_id, sid))
        if ev is None:
            errors.append(f"Allocation {(ad_id, sid)} has no evaluation record")
            continue
        if not ev.eligible_to_fund:
            errors.append(f"Ineligible allocation {(ad_id, sid)}: {ev.exclusion_reasons}")
        if ev.active_ad_limit and ev.active_ad_limit["max_spend_usd"] is not None:
            if amt > float(ev.active_ad_limit["max_spend_usd"]) + 1e-4:
                errors.append(f"Allocation {amt} exceeds ad_limit for {(ad_id, sid)}")
        scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
        if ev.scope["max_spend_usd"] is not None:
            if scope_spend[sid] > float(ev.scope["max_spend_usd"]) + 1e-4:
                errors.append(f"Scope spend {scope_spend[sid]} exceeds max_spend_usd for {sid}")

    shared_cap = parse_shared_ad_cap(req.question, req.as_of)
    if shared_cap:
        shared_ids = set(shared_cap["ad_ids"])
        shared_spend = sum(float(a["allocation_usd"]) for a in allocations if a["ad_variant_id"] in shared_ids)
        if shared_spend > float(shared_cap["max_spend_usd"]) + 1e-4:
            errors.append(
                f"Shared spend {shared_spend} across {sorted(shared_ids)} exceeds active shared cap {shared_cap['max_spend_usd']}"
            )

    # 3. decision_metrics schema
    if not isinstance(decision_metrics, list):
        errors.append("decision_metrics_json must be a list")

    # 4. creative_recommendations schema
    if not isinstance(creative_recommendations, list):
        errors.append("creative_recommendations_json must be a list")
    else:
        for i, item in enumerate(creative_recommendations):
            if not isinstance(item, dict):
                errors.append(f"creative_recommendations[{i}] must be an object")
                continue
            for key in ("element", "proposed_change"):
                if not item.get(key):
                    errors.append(f"creative_recommendations[{i}] missing '{key}'")
            if "ad_variant_id" not in item:
                errors.append(f"creative_recommendations[{i}] missing 'ad_variant_id' (use null if new)")
            src = item.get("source_id")
            if src and src not in valid_source_ids:
                errors.append(f"creative_recommendations[{i}] invalid source_id '{src}'")

    # 5. comparisons schema
    if not isinstance(comparisons, list):
        errors.append("comparisons_json must be a list")
    else:
        for i, comp in enumerate(comparisons):
            if not isinstance(comp, dict):
                errors.append(f"comparisons[{i}] must be an object")
                continue
            status = comp.get("status")
            if status not in ("analyzed", "proposed"):
                errors.append(f"comparisons[{i}] invalid status '{status}'")
            for list_field in ("arms", "varied", "held_fixed"):
                if not isinstance(comp.get(list_field), list) or not comp[list_field]:
                    errors.append(f"comparisons[{i}].{list_field} must be a non-empty list of strings")
            if status == "analyzed":
                cid = comp.get("comparison_id")
                if not cid or cid not in valid_source_ids:
                    errors.append(f"comparisons[{i}] analyzed comparison_id '{cid}' not in case records")
                if not comp.get("finding"):
                    errors.append(f"comparisons[{i}] analyzed missing 'finding'")
            elif status == "proposed":
                if comp.get("comparison_id") is not None:
                    errors.append(f"comparisons[{i}] proposed comparison_id must be null")
                if not comp.get("decision_rule"):
                    errors.append(f"comparisons[{i}] proposed missing 'decision_rule'")
                if "estimated_cost_usd" in comp and "fits_budget" in comp:
                    est = float(comp["estimated_cost_usd"])
                    avail = float(comp.get("available_for_test_usd", unallocated_budget_usd))
                    expected_fit = est <= avail + 1e-6
                    if bool(comp["fits_budget"]) != expected_fit:
                        errors.append(
                            f"comparisons[{i}] fits_budget={comp['fits_budget']} contradicts est={est} vs avail={avail}"
                        )

    # 6. evidence_refs schema and source_id grounding
    if not isinstance(evidence_refs, list) or not evidence_refs:
        errors.append("evidence_refs_json must be a non-empty list")
    else:
        for i, ref in enumerate(evidence_refs):
            if not isinstance(ref, dict) or not ref.get("source_id") or not ref.get("detail"):
                errors.append(f"evidence_refs[{i}] must have non-empty 'source_id' and 'detail'")
            elif ref["source_id"] not in valid_source_ids:
                errors.append(f"evidence_refs[{i}] unknown source_id '{ref['source_id']}'")

    # 7. rationale
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be a non-empty string")

    return errors


def compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
