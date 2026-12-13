"""Validate deterministic engine and optional full LLM output against the 37 worked samples."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config import SAMPLE_OUTPUT_CSV, SAMPLE_REQUESTS_CSV
from data.db import DatasetRepository, load_requests
from engine.ab_testing import summarize_ab_tests
from engine.metrics import evaluate_placements
from engine.optimizer import allocate_budget


def run_deterministic_sample_check() -> tuple[int, int, int, int]:
    """Check deterministic allocations and decision_metrics across all 37 sample requests."""
    repo = DatasetRepository()
    reqs = load_requests(SAMPLE_REQUESTS_CSV)
    with SAMPLE_OUTPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        expected = {r["case_id"]: r for r in csv.DictReader(f)}

    alloc_ok = 0
    dm_ok = 0
    dm_total = 0
    ab_ok = 0
    ab_expected_cases = 0

    for req in reqs:
        scopes = repo.get_case_scopes(req.case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        ads_by_id = {a["ad_id"]: a for a in repo.get_campaign_ads(req.campaign_id)}
        deliveries = repo.get_deliveries_for_scopes(scope_ids, req.as_of)
        deliv_ids = [d["delivery_id"] for d in deliveries]
        evals = evaluate_placements(
            req,
            scopes,
            ads_by_id,
            deliveries,
            repo.get_outcome_reports(deliv_ids, req.as_of),
            repo.get_secondary_reports(deliv_ids, req.as_of),
            repo.get_active_ad_limits(scope_ids, req.as_of),
        )
        res = allocate_budget(req, evals)

        exp = expected[req.case_id]
        exp_alloc = json.loads(exp["allocations_json"])
        exp_unalloc = float(exp["unallocated_budget_usd"])
        got_set = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in res.allocations)
        exp_set = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in exp_alloc)
        if got_set == exp_set and abs(float(res.unallocated_budget_usd) - exp_unalloc) < 1e-6:
            alloc_ok += 1

        by_key = {(e.ad_id, e.scope["scope_id"]): e for e in evals}
        for exp_dm in json.loads(exp["decision_metrics_json"]):
            dm_total += 1
            e = by_key.get((exp_dm["ad_variant_id"], exp_dm["scope"]["scope_id"]))
            if not e:
                continue
            p_ok = e.primary_status == exp_dm["primary"]["status"] and (
                e.primary_value == exp_dm["primary"]["value"]
                or (
                    e.primary_value is not None
                    and exp_dm["primary"]["value"] is not None
                    and abs(e.primary_value - exp_dm["primary"]["value"]) <= 0.02
                )
            )
            s_ok = (
                e.secondary_status == exp_dm["secondary"]["status"]
                and e.meets_secondary_limit == exp_dm["secondary"]["meets_limit"]
                and (
                    e.secondary_value_pct == exp_dm["secondary"]["value"]
                    or (
                        e.secondary_value_pct is not None
                        and exp_dm["secondary"]["value"] is not None
                        and abs(e.secondary_value_pct - exp_dm["secondary"]["value"]) <= 0.02
                    )
                )
            )
            if p_ok and s_ok:
                dm_ok += 1

        exp_analyzed = [c["comparison_id"] for c in json.loads(exp["comparisons_json"]) if c.get("status") == "analyzed"]
        if exp_analyzed:
            ab_expected_cases += 1
            got_ab = {c["comparison_id"] for c in summarize_ab_tests(repo, req, deliv_ids, ads_by_id)}
            if set(exp_analyzed).issubset(got_ab):
                ab_ok += 1

    repo.close()
    print(f"Deterministic allocations: {alloc_ok}/{len(reqs)}")
    print(f"Deterministic decision_metrics: {dm_ok}/{dm_total}")
    print(f"Completed A/B test retrieval: {ab_ok}/{ab_expected_cases}")
    return alloc_ok, len(reqs), dm_ok, dm_total


def run_full_sample_csv_check(sample_output_csv: Path) -> None:
    """Compare a full LLM sample run CSV against dataset/sample_output.csv."""
    with SAMPLE_OUTPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        expected = {r["case_id"]: r for r in csv.DictReader(f)}
    with sample_output_csv.open("r", encoding="utf-8", newline="") as f:
        actual = {r["case_id"]: r for r in csv.DictReader(f)}

    alloc_ok = 0
    creative_cov = 0
    creative_total = 0
    comp_cov = 0
    comp_total = 0

    for cid, exp in expected.items():
        act = actual.get(cid)
        if not act:
            continue
        if sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in json.loads(act["allocations_json"])
        ) == sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in json.loads(exp["allocations_json"])
        ):
            alloc_ok += 1
        if json.loads(exp["creative_recommendations_json"]):
            creative_total += 1
            if json.loads(act["creative_recommendations_json"]):
                creative_cov += 1
        if json.loads(exp["comparisons_json"]):
            comp_total += 1
            if json.loads(act["comparisons_json"]):
                comp_cov += 1

    print(f"Full sample LLM run -> allocations: {alloc_ok}/{len(expected)}, creative coverage: {creative_cov}/{creative_total}, comparison coverage: {comp_cov}/{comp_total}")


if __name__ == "__main__":
    a_ok, a_tot, d_ok, d_tot = run_deterministic_sample_check()
    sample_csv = CODE_ROOT / "sample_run_output.csv"
    if sample_csv.exists():
        run_full_sample_csv_check(sample_csv)
    if a_ok != a_tot or d_ok != d_tot:
        raise SystemExit(1)
