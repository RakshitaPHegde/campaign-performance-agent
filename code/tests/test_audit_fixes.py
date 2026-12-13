"""Unit tests for audit improvements (synthetic fixtures; no hardcoded dataset IDs)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from agent.verifier import verify_case_output
from data.db import MarketingRequest, parse_campaign_brief
from engine.metrics import (
    PlacementEvaluation,
    parse_ad_contributions_from_question,
    parse_contribution_from_limit_reason,
)
from engine.offline_analyst import (
    _build_analyzed_comparisons,
    _media_technical_note,
    _parse_varied_and_fixed,
    synthesize_offline_decision,
)
from engine.optimizer import allocate_budget, parse_shared_ad_cap
from evaluation.main import _verify_case_independently


def _make_req(**overrides) -> MarketingRequest:
    base = dict(
        case_id="test_case_01",
        campaign_id="test_camp_01",
        question="Allocate budget.",
        as_of="2026-05-10",
        decision_deadline="2026-05-12",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="qualifying_order",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    base.update(overrides)
    return MarketingRequest(**base)


def _make_eval(**overrides) -> PlacementEvaluation:
    base = dict(
        ad_id="ad_1",
        ad_source="campaign",
        brand="TestBrand",
        ad_copy="First sentence. Second sentence.",
        cta="Learn More",
        media_path="media/test.jpg",
        scope={"scope_id": "scope_1", "region": "RegionA", "eligible": 1, "max_spend_usd": 100.0},
        deliveries=[{"delivery_id": "deliv_1", "spend_usd": 50.0}],
        spend_usd=50.0,
        impressions=1000,
        clicks=50,
        interactions=None,
        video_starts=None,
        qualifying_outcomes=10,
        outcome_status="confirmed",
        outcome_report_ids=["out_1"],
        outcome_settles_on=None,
        funnel_events={},
        secondary_numerator=2,
        secondary_denominator=50,
        secondary_value_pct=4.0,
        secondary_status="confirmed",
        secondary_report_ids=["sec_1"],
        secondary_settles_on=None,
        secondary_window_days=7,
        meets_secondary_limit=True,
        primary_metric_name="cost_per_outcome",
        primary_value=5.0,
        primary_unit="USD",
        primary_status="confirmed",
        net_unit_value_usd=None,
        efficiency_per_dollar=0.2,
        active_ad_limit=None,
        effective_cap_usd=100.0,
        block_mode=None,
        block_price_usd=None,
        projected_outcomes=None,
        projected_net_value_usd=None,
        eligible_to_fund=True,
        exclusion_reasons=[],
    )
    base.update(overrides)
    return PlacementEvaluation(**base)


class AuditFixesTest(unittest.TestCase):
    def test_dated_contribution_eligibility(self) -> None:
        q = (
            "The signed contribution terms published and effective on 2026-05-08 are $15 per qualifying unit for ad_1 and $18 for ad_2. "
            "The signed contribution terms published and effective on 2026-05-12 are $25 per qualifying unit for ad_1 and $28 for ad_2."
        )
        c_before = parse_ad_contributions_from_question(q, as_of="2026-05-10")
        self.assertEqual(c_before, {"ad_1": 15.0, "ad_2": 18.0})
        c_after = parse_ad_contributions_from_question(q, as_of="2026-05-12")
        self.assertEqual(c_after, {"ad_1": 25.0, "ad_2": 28.0})
        self.assertIsNone(
            parse_contribution_from_limit_reason("Next-cycle finance revision: contribution $30.00 before incentive. Not approved for the current booking.")
        )

    def test_shared_cap_multi_ad_and_verifier(self) -> None:
        q = (
            "The shared cap covers ad_1, ad_2, and ad_3 together. "
            "The shared cap published and effective on 2026-05-05 was $90. "
            "The shared cap published and effective on 2026-05-15 is $120."
        )
        sc = parse_shared_ad_cap(q, as_of="2026-05-10")
        self.assertIsNotNone(sc)
        assert sc is not None
        self.assertEqual(sc["ad_ids"], ["ad_1", "ad_2", "ad_3"])
        self.assertEqual(sc["max_spend_usd"], 90.0)

        req = _make_req(question=q, budget_usd=100.0)
        ev1 = _make_eval(ad_id="ad_1", scope={"scope_id": "scope_1", "region": "R1", "eligible": 1, "max_spend_usd": 70.0}, efficiency_per_dollar=0.3)
        ev2 = _make_eval(ad_id="ad_2", scope={"scope_id": "scope_2", "region": "R2", "eligible": 1, "max_spend_usd": 70.0}, efficiency_per_dollar=0.2)
        res = allocate_budget(req, [ev1, ev2])
        total_shared = sum(a["allocation_usd"] for a in res.allocations)
        self.assertEqual(total_shared, 90)
        self.assertEqual(res.unallocated_budget_usd, 10)

        # Verifier must reject allocations violating shared cap
        bad_allocs = [
            {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 70},
            {"ad_variant_id": "ad_2", "scope": {"scope_id": "scope_2"}, "allocation_usd": 30},
        ]
        errs = verify_case_output(
            req=req,
            allocations=bad_allocs,
            unallocated_budget_usd=0.0,
            decision_metrics=[],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=[{"source_id": "test_case_01", "detail": "ok"}],
            rationale="test",
            evaluations=[ev1, ev2],
            valid_source_ids={"test_case_01"},
        )
        self.assertTrue(any("Shared spend" in e for e in errs))

    def test_ab_parsing_and_objective_findings(self) -> None:
        comp = {
            "comparison_id": "ab-test_999",
            "pooling_valid": True,
            "assignment_warnings": [],
            "arms": [
                {
                    "arm_id": "arm_01",
                    "delivery_ids": ["d1"],
                    "ad_ids": ["ad_1"],
                    "ad_copies": ["Original line."],
                    "ctas": ["Learn More"],
                    "media_paths": ["m1.jpg"],
                    "spend_usd": 100.0,
                    "qualifying_outcomes": 10,
                    "cost_per_outcome": 10.0,
                    "net_unit_value_usd": 20.0,
                    "net_value_usd": 100.0,
                    "secondary_numerator": 2,
                    "secondary_denominator": 50,
                    "secondary_value_pct": 4.0,
                    "meets_limit": True,
                    "changed_element": "This is the control. The caption opens with “Original line.”. The button reads “Learn More”. Arm B contains the change. Added an opening line to the existing ad copy. The CTA changed from “Learn More” to “Shop Now”.",
                    "held_fixed": "Both arms shared audience, CTA label, and spend.",
                },
                {
                    "arm_id": "arm_02",
                    "delivery_ids": ["d2"],
                    "ad_ids": ["ad_2"],
                    "ad_copies": ["New opener.\nOriginal line."],
                    "ctas": ["Shop Now"],
                    "media_paths": ["m1.jpg"],
                    "spend_usd": 100.0,
                    "qualifying_outcomes": 15,
                    "cost_per_outcome": 6.67,
                    "net_unit_value_usd": 20.0,
                    "net_value_usd": 200.0,
                    "secondary_numerator": 3,
                    "secondary_denominator": 60,
                    "secondary_value_pct": 5.0,
                    "meets_limit": True,
                    "changed_element": "This is the treatment. The caption opens with “New opener.”. The button reads “Shop Now”. Added an opening line to the existing ad copy. The CTA changed from “Learn More” to “Shop Now”.",
                    "held_fixed": "Both arms shared audience, CTA label, and spend.",
                },
            ],
        }
        varied, fixed = _parse_varied_and_fixed(comp)
        self.assertGreaterEqual(len(varied), 2)
        self.assertFalse(any("cta" in h.lower() for h in fixed))

        req_nv = _make_req(objective="net_value")
        analyzed_nv = _build_analyzed_comparisons(req_nv, [comp])
        self.assertIn("net value $100", analyzed_nv[0]["finding"])
        self.assertIn("net value $200", analyzed_nv[0]["finding"])
        self.assertIn("Multiple differences", analyzed_nv[0]["finding"])

        req_max = _make_req(objective="max_confirmed_outcomes")
        analyzed_max = _build_analyzed_comparisons(req_max, [comp])
        self.assertIn("15 qualifying outcomes on $100 spend", analyzed_max[0]["finding"])

    def test_brief_parsing_ad_limit_creative_and_no_vision_claim(self) -> None:
        brief = {
            "campaign_id": "test_camp_01",
            "file": "dataset/campaign_briefs/sample.md",
            "content": (
                "# Sample · Test\n\n- **Campaign ID** `test_camp_01`\n\n"
                "## What the campaign is about\n\nDrive qualified test orders.\n\n"
                "## Success criteria\n\n- **Primary metric** Cost per order.\n- **Qualifying outcome** One paid order.\n\n"
                "## Budget\n\n- **Total budget** USD 300.\n- **Testing allowance** Up to USD 150.\n- **Decision deadline** Within 3 days.\n"
            ),
        }
        parsed_b = parse_campaign_brief(brief)
        self.assertEqual(parsed_b["testing_allowance"], "Up to USD 150.")

        # Offline cv2 metadata must NOT produce semantic vision claim
        note = _media_technical_note(
            "media/test.jpg",
            {"media/test.jpg": {"media_type": "image", "inspection_mode": "offline_cv2_metadata", "width_px": 800, "height_px": 600}},
        )
        self.assertIn("800x600", note)
        self.assertNotIn("vision inspection", note.lower())

        lim = {
            "limit_id": "ad-limit_999",
            "scope_id": "scope_1",
            "ad_id": "ad_1",
            "max_spend_usd": 100.0,
            "remaining_capacity": None,
            "effective_on": "2026-05-09",
            "reported_on": "2026-05-09",
            "reason": "Show a single cup and keep Learn More.",
        }
        ev = _make_eval(active_ad_limit=lim)
        req = _make_req(
            question="Which existing ad can we fund under the placement review, and what exactly should we keep visible? Should pricing appear before the demo?",
        )
        alloc = allocate_budget(req, [ev])
        out = synthesize_offline_decision(
            req=req,
            brief=brief,
            scopes=[ev.scope],
            ads=[{"ad_id": "ad_1", "ad_source": "campaign", "brand": "TestBrand", "ad_copy": ev.ad_copy, "cta": ev.cta, "media_path": ev.media_path}],
            ads_by_id={"ad_1": {"ad_id": "ad_1", "ad_source": "campaign", "brand": "TestBrand", "ad_copy": ev.ad_copy, "cta": ev.cta, "media_path": ev.media_path}},
            evaluations=[ev],
            alloc_result=alloc,
            ab_tests=[],
            video_segments=[],
            peer_ads=[],
            peer_delivs=[],
            peer_outcomes=[],
            peer_secondaries=[],
            media_descriptions={"media/test.jpg": {"media_type": "image", "inspection_mode": "offline_cv2_metadata", "width_px": 800, "height_px": 600}},
        )
        self.assertTrue(out["creative_recommendations_json"])
        self.assertIn("Show a single cup", out["creative_recommendations_json"][0]["proposed_change"])
        self.assertTrue(any(c.get("status") == "proposed" for c in out["comparisons_json"]))
        self.assertTrue(any(r.get("source_id") == "dataset/campaign_briefs/sample.md" for r in out["evidence_refs_json"]))

    def test_independent_evaluator_catches_numeric_and_missing_warnings(self) -> None:
        req = {
            "case_id": "test_case_01",
            "campaign_id": "test_camp_01",
            "question": "Which existing ad can we fund under the placement review, and what exactly should we keep visible? Propose a follow-up A/B test.",
            "as_of": "2026-05-10",
            "decision_deadline": "2026-05-12",
            "budget_usd": 100.0,
            "objective": "cost_per_outcome",
            "success_event": "qualifying_order",
            "outcome_value_usd": None,
            "incentive_cost_usd": None,
            "secondary_metric": "return_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10.0,
        }
        gt = {
            "scope_ids": ["scope_1"],
            "deliv_ids": ["deliv_1"],
            "ab_rows": [],
            "vs_rows": [],
            "valid_source_ids": {"test_case_01", "scope_1"},
            "shared_cap": None,
            "placements": {
                ("scope_1", "ad_1"): {
                    "scope_id": "scope_1",
                    "ad_id": "ad_1",
                    "ad_source": "campaign",
                    "scope": {"scope_id": "scope_1", "eligible": 1, "max_spend_usd": 100.0},
                    "active_limit": None,
                    "spend_usd": 50.0,
                    "qualifying_outcomes": 10,
                    "outcome_status": "confirmed",
                    "secondary_numerator": 2,
                    "secondary_denominator": 50,
                    "secondary_value_pct": 4.0,
                    "secondary_status": "confirmed",
                    "meets_limit": True,
                    "primary_value": 5.0,
                    "primary_status": "confirmed",
                    "projected_outcomes": None,
                    "projected_net_value_usd": None,
                    "effective_cap_usd": 100.0,
                    "block_mode": None,
                    "block_price_usd": None,
                    "eligible_to_fund": True,
                    "exclusion_reasons": [],
                }
            },
        }
        row = {
            "case_id": "test_case_01",
            "allocations_json": '[{"ad_variant_id":"ad_1","scope":{"scope_id":"scope_1"},"allocation_usd":100}]',
            "unallocated_budget_usd": "0",
            "decision_metrics_json": '[{"ad_variant_id":"ad_1","scope":{"scope_id":"scope_1"},"spend_usd":50.0,"qualifying_outcomes":10,"primary":{"name":"cost_per_outcome","value":99.0,"unit":"USD","status":"confirmed"},"secondary":{"name":"return_rate","value":4.0,"unit":"percent","status":"confirmed","operator":"<=","limit":10.0,"meets_limit":true}}]',
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": '[{"source_id":"test_case_01","detail":"ok"}]',
            "rationale": "Test rationale.",
        }
        errs, warns, _ = _verify_case_independently(
            req=req,
            row=row,
            gt=gt,
            trace_path=Path("nonexistent_trace.json"),
            is_offline_mode=True,
        )
        self.assertTrue(any("primary value mismatch" in e for e in errs))
        self.assertTrue(any("missing creative recommendation" in w for w in warns))
        self.assertTrue(any("missing proposed A/B test" in w for w in warns))


if __name__ == "__main__":
    unittest.main()
