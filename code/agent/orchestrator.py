"""Per-case agent orchestrator supporting offline deterministic mode and optional LLM hybrid mode."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent.llm_client import LLMClient
from agent.prompts import SYSTEM_PROMPT, build_case_user_prompt, build_repair_prompt
from agent.verifier import compact_json, verify_case_output
from data.db import DatasetRepository, MarketingRequest, parse_campaign_brief
from data.media_cache import MediaCache
from engine.ab_testing import (
    compute_video_segments_summary,
    extract_test_pricing_hints,
    summarize_ab_tests,
)
from engine.metrics import PlacementEvaluation, evaluate_placements
from engine.offline_analyst import synthesize_offline_decision
from engine.optimizer import allocate_budget


def build_decision_metrics_json(
    req: MarketingRequest, evaluations: list[PlacementEvaluation]
) -> list[dict[str, Any]]:
    """Build deterministic decision_metrics_json strictly matching output_json.md."""
    rows: list[dict[str, Any]] = []
    for e in evaluations:
        if e.ad_source != "campaign":
            continue
        if e.scope["eligible"] != 1 and not e.active_ad_limit:
            continue
        sec_obj: dict[str, Any] = {
            "name": req.secondary_metric,
            "value": e.secondary_value_pct,
            "unit": "percent",
            "status": e.secondary_status,
            "operator": req.secondary_operator,
            "limit": req.secondary_limit_pct,
            "meets_limit": e.meets_secondary_limit,
        }
        if e.secondary_numerator is not None:
            sec_obj["numerator"] = e.secondary_numerator
        if e.secondary_denominator is not None:
            sec_obj["denominator"] = e.secondary_denominator

        item: dict[str, Any] = {
            "ad_variant_id": e.ad_id,
            "scope": {"scope_id": e.scope["scope_id"]},
            "spend_usd": e.spend_usd,
            "qualifying_outcomes": e.qualifying_outcomes,
            "primary": {
                "name": e.primary_metric_name,
                "value": e.primary_value,
                "unit": e.primary_unit,
                "status": e.primary_status,
            },
            "secondary": sec_obj,
        }
        if e.projected_outcomes is not None:
            item["projected_outcomes"] = e.projected_outcomes
        if e.projected_net_value_usd is not None:
            item["projected_net_value_usd"] = e.projected_net_value_usd
        rows.append(item)

    if not rows:
        for e in evaluations:
            if e.ad_source != "campaign":
                continue
            rows.append(
                {
                    "ad_variant_id": e.ad_id,
                    "scope": {"scope_id": e.scope["scope_id"]},
                    "spend_usd": e.spend_usd,
                    "qualifying_outcomes": e.qualifying_outcomes,
                    "primary": {
                        "name": e.primary_metric_name,
                        "value": e.primary_value,
                        "unit": e.primary_unit,
                        "status": e.primary_status,
                    },
                    "secondary": {
                        "name": req.secondary_metric,
                        "value": e.secondary_value_pct,
                        "unit": "percent",
                        "status": e.secondary_status,
                        "operator": req.secondary_operator,
                        "limit": req.secondary_limit_pct,
                        "meets_limit": e.meets_secondary_limit,
                    },
                }
            )
    return rows


def run_single_case(
    *,
    req: MarketingRequest,
    repo: DatasetRepository,
    llm: LLMClient | None,
    media_cache: MediaCache,
    traces_dir: Path,
) -> dict[str, Any]:
    """Execute end-to-end retrieval, deterministic optimization, creative/A/B analysis, and verification."""
    is_offline = llm is None or llm.config.provider == "offline"
    brief = repo.get_campaign_brief(req.campaign_id)
    scopes = repo.get_case_scopes(req.case_id)
    scope_ids = [s["scope_id"] for s in scopes]
    ads = repo.get_campaign_ads(req.campaign_id)
    ads_by_id = {a["ad_id"]: a for a in ads}

    deliveries = repo.get_deliveries_for_scopes(scope_ids, req.as_of)
    deliv_ids = [d["delivery_id"] for d in deliveries]
    deliveries_by_id = {d["delivery_id"]: d for d in deliveries}

    outcome_reports = repo.get_outcome_reports(deliv_ids, req.as_of)
    secondary_reports = repo.get_secondary_reports(deliv_ids, req.as_of)
    active_limits = repo.get_active_ad_limits(scope_ids, req.as_of)

    evaluations = evaluate_placements(
        req, scopes, ads_by_id, deliveries, outcome_reports, secondary_reports, active_limits
    )
    alloc_result = allocate_budget(req, evaluations)
    decision_metrics = build_decision_metrics_json(req, evaluations)

    ab_tests = summarize_ab_tests(repo, req, deliv_ids, ads_by_id, active_limits=active_limits)
    video_segments = compute_video_segments_summary(repo, deliv_ids, deliveries_by_id, req.as_of)

    peer_ads = [a for a in ads if a["ad_source"] == "peer"]
    peer_delivs = repo.get_peer_deliveries_for_ads([a["ad_id"] for a in peer_ads], req.as_of)
    peer_deliv_ids = [d["delivery_id"] for d in peer_delivs]
    peer_outcomes = repo.get_outcome_reports(peer_deliv_ids, req.as_of)
    peer_secondaries = repo.get_secondary_reports(peer_deliv_ids, req.as_of)
    peer_video_segments = compute_video_segments_summary(
        repo,
        peer_deliv_ids,
        {d["delivery_id"]: d for d in peer_delivs},
        req.as_of,
    )

    q_low = req.question.lower()
    needs_media = is_offline or any(
        kw in q_low
        for kw in (
            "video",
            "image",
            "still",
            "photo",
            "opening",
            "timestamp",
            "scene",
            "cup",
            "creative",
            "test",
            "peer",
            "edit",
            "shot",
            "frame",
            "borrow",
            "new ",
        )
    ) or bool(video_segments) or bool(ab_tests) or bool(peer_ads)

    media_descriptions: dict[str, Any] = {}
    if needs_media:
        for a in ads:
            mpath = a.get("media_path") or ""
            if mpath and mpath not in media_descriptions:
                desc = media_cache.get_or_inspect(
                    media_path=mpath,
                    llm=None if is_offline else llm,
                    case_id=req.case_id,
                )
                if desc is not None:
                    media_descriptions[mpath] = desc

    valid_source_ids: set[str] = {req.case_id, req.campaign_id}
    if brief.get("file"):
        valid_source_ids.add(brief["file"])
    for s in scopes:
        valid_source_ids.add(s["scope_id"])
    for a in ads:
        valid_source_ids.add(a["ad_id"])
    for d in deliveries + peer_delivs:
        valid_source_ids.add(d["delivery_id"])
    for rep in outcome_reports + secondary_reports + peer_outcomes + peer_secondaries:
        valid_source_ids.add(rep["report_id"])
    for lim in active_limits.values():
        valid_source_ids.add(lim["limit_id"])
    for comp in ab_tests:
        valid_source_ids.add(comp["comparison_id"])
        for arm in comp["arms"]:
            for did in arm["delivery_ids"]:
                valid_source_ids.add(did)
    for vs in video_segments + peer_video_segments:
        valid_source_ids.add(vs["segment_report_id"])

    ab_deliv_ids = [
        did
        for comp in ab_tests
        for arm in comp["arms"]
        for did in arm["delivery_ids"]
        if did not in deliveries_by_id
    ]
    if ab_deliv_ids:
        for rep in repo.get_outcome_reports(ab_deliv_ids, req.as_of) + repo.get_secondary_reports(ab_deliv_ids, req.as_of):
            valid_source_ids.add(rep["report_id"])

    repair_attempts = 0
    if is_offline:
        analyst_out = synthesize_offline_decision(
            req=req,
            brief=brief,
            scopes=scopes,
            ads=ads,
            ads_by_id=ads_by_id,
            evaluations=evaluations,
            alloc_result=alloc_result,
            ab_tests=ab_tests,
            video_segments=video_segments,
            peer_ads=peer_ads,
            peer_delivs=peer_delivs,
            peer_outcomes=peer_outcomes,
            peer_secondaries=peer_secondaries,
            media_descriptions=media_descriptions,
        )
        creative_recs = analyst_out["creative_recommendations_json"]
        comparisons = analyst_out["comparisons_json"]
        evidence_refs = analyst_out["evidence_refs_json"]
        rationale = analyst_out["rationale"]
        errors = verify_case_output(
            req=req,
            allocations=alloc_result.allocations,
            unallocated_budget_usd=alloc_result.unallocated_budget_usd,
            decision_metrics=decision_metrics,
            creative_recommendations=creative_recs,
            comparisons=comparisons,
            evidence_refs=evidence_refs,
            rationale=rationale,
            evaluations=evaluations,
            valid_source_ids=valid_source_ids,
        )
    else:
        dossier = {
            "request": asdict(req),
            "campaign_brief": brief,
            "parsed_brief": parse_campaign_brief(brief),
            "scopes": scopes,
            "ads": ads,
            "media_descriptions": media_descriptions,
            "placements_evaluated": [
                {
                    "ad_id": e.ad_id,
                    "scope_id": e.scope["scope_id"],
                    "region": e.scope["region"],
                    "eligible": e.scope["eligible"],
                    "scope_max_spend_usd": e.scope["max_spend_usd"],
                    "spend_usd": e.spend_usd,
                    "qualifying_outcomes": e.qualifying_outcomes,
                    "outcome_status": e.outcome_status,
                    "outcome_report_ids": e.outcome_report_ids,
                    "outcome_settles_on": e.outcome_settles_on,
                    "funnel_events": e.funnel_events,
                    "secondary_numerator": e.secondary_numerator,
                    "secondary_denominator": e.secondary_denominator,
                    "secondary_value_pct": e.secondary_value_pct,
                    "secondary_status": e.secondary_status,
                    "secondary_report_ids": e.secondary_report_ids,
                    "secondary_settles_on": e.secondary_settles_on,
                    "secondary_window_days": e.secondary_window_days,
                    "meets_secondary_limit": e.meets_secondary_limit,
                    "primary_metric_name": e.primary_metric_name,
                    "primary_value": e.primary_value,
                    "primary_status": e.primary_status,
                    "net_unit_value_usd": e.net_unit_value_usd,
                    "active_ad_limit": e.active_ad_limit,
                    "effective_cap_usd": e.effective_cap_usd,
                    "block_mode": e.block_mode,
                    "block_price_usd": e.block_price_usd,
                    "projected_outcomes": e.projected_outcomes,
                    "projected_net_value_usd": e.projected_net_value_usd,
                    "eligible_to_fund": e.eligible_to_fund,
                    "exclusion_reasons": e.exclusion_reasons,
                }
                for e in evaluations
            ],
            "deterministic_allocation_plan": {
                "allocations_json": alloc_result.allocations,
                "unallocated_budget_usd": alloc_result.unallocated_budget_usd,
                "shared_cap_applied": alloc_result.shared_cap_applied,
            },
            "ab_tests": ab_tests,
            "video_segments": video_segments,
            "peer_context": {
                "peer_ads": peer_ads,
                "peer_deliveries": peer_delivs,
                "peer_outcomes": peer_outcomes,
                "peer_secondaries": peer_secondaries,
                "peer_video_segments": peer_video_segments,
            }
            if peer_ads
            else {},
            "test_pricing_hints": extract_test_pricing_hints(
                req.question,
                limit_reasons=[l["reason"] for l in active_limits.values()],
                as_of=req.as_of,
            ),
            "valid_source_ids": sorted(valid_source_ids),
        }

        dossier_str = json.dumps(dossier, ensure_ascii=False)
        assert llm is not None
        llm_out = llm.generate_json(
            case_id=req.case_id,
            purpose="case_reasoning",
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_case_user_prompt(dossier_str),
        )
        creative_recs = llm_out.get("creative_recommendations_json", [])
        comparisons = llm_out.get("comparisons_json", [])
        evidence_refs = llm_out.get("evidence_refs_json", [])
        rationale = llm_out.get("rationale", "")

        errors = verify_case_output(
            req=req,
            allocations=alloc_result.allocations,
            unallocated_budget_usd=alloc_result.unallocated_budget_usd,
            decision_metrics=decision_metrics,
            creative_recommendations=creative_recs,
            comparisons=comparisons,
            evidence_refs=evidence_refs,
            rationale=rationale,
            evaluations=evaluations,
            valid_source_ids=valid_source_ids,
        )
        if errors:
            repair_attempts = 1
            repaired = llm.generate_json(
                case_id=req.case_id,
                purpose="case_repair",
                system_prompt=SYSTEM_PROMPT,
                user_prompt=build_repair_prompt(
                    dossier_str,
                    json.dumps(llm_out, ensure_ascii=False),
                    errors,
                ),
            )
            creative_recs = repaired.get("creative_recommendations_json", [])
            comparisons = repaired.get("comparisons_json", [])
            evidence_refs = repaired.get("evidence_refs_json", [])
            rationale = repaired.get("rationale", "")
            errors = verify_case_output(
                req=req,
                allocations=alloc_result.allocations,
                unallocated_budget_usd=alloc_result.unallocated_budget_usd,
                decision_metrics=decision_metrics,
                creative_recommendations=creative_recs,
                comparisons=comparisons,
                evidence_refs=evidence_refs,
                rationale=rationale,
                evaluations=evaluations,
                valid_source_ids=valid_source_ids,
            )

    csv_row = {
        "case_id": req.case_id,
        "allocations_json": compact_json(alloc_result.allocations),
        "unallocated_budget_usd": alloc_result.unallocated_budget_usd,
        "decision_metrics_json": compact_json(decision_metrics),
        "creative_recommendations_json": compact_json(creative_recs),
        "comparisons_json": compact_json(comparisons),
        "evidence_refs_json": compact_json(evidence_refs),
        "rationale": str(rationale).strip(),
    }

    trace = {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "execution_mode": "offline_deterministic" if is_offline else f"llm_hybrid:{llm.config.provider}/{llm.config.model}",
        "as_of": req.as_of,
        "decision_deadline": req.decision_deadline,
        "retrieval": {
            "scope_ids": scope_ids,
            "delivery_ids": deliv_ids,
            "outcome_report_ids": [r["report_id"] for r in outcome_reports],
            "secondary_report_ids": [r["report_id"] for r in secondary_reports],
            "active_limit_ids": [l["limit_id"] for l in active_limits.values()],
            "ab_test_ids": [c["comparison_id"] for c in ab_tests],
            "video_segment_ids": [v["segment_report_id"] for v in video_segments],
            "media_inspected": sorted(media_descriptions.keys()),
        },
        "deterministic_allocation": {
            "allocations": alloc_result.allocations,
            "unallocated_budget_usd": alloc_result.unallocated_budget_usd,
            "shared_cap_applied": alloc_result.shared_cap_applied,
        },
        "decision_metrics": decision_metrics,
        "repair_attempts": repair_attempts,
        "verification_errors": errors,
        "output_row": csv_row,
    }
    traces_dir.mkdir(parents=True, exist_ok=True)
    (traces_dir / f"{req.case_id}.json").write_text(
        json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return csv_row
