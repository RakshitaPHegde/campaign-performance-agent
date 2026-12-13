# Campaign Decision Agent & Evaluator (`code/`)

Offline-first deterministic Python + SQLite solution (with optional multimodal/LLM support) for **Are the Campaigns Working?** (HackerRank Orchestrate December 2026).

## Architecture

1. **Temporal Data Layer (`data/db.py`)**: Read-only SQLite gateway across all 8 databases and `dataset/campaign_briefs/*.md`, strictly enforcing `delivery_date <= as_of`, `reported_on <= as_of`, and `effective_on <= as_of`.
2. **Deterministic Metrics & Optimizer (`engine/metrics.py`, `engine/optimizer.py`, `engine/ab_testing.py`)**:
   - Computes exact `cost_per_outcome`, `net_value` (supporting `outcome_value_usd`, `incentive_cost_usd`, and signed contribution terms in `ad_limits.reason` or the request), and `max_confirmed_outcomes`.
   - Enforces `secondary_operator` (`<=` / `>=`) and rejects pending/missing secondary reports (`meets_limit: null`).
   - Resolves `case_scopes.max_spend_usd`, `ad_limits.max_spend_usd`, temporal shared ad-pair caps, indivisible signed blocks, and full-budget reservation alternatives.
   - Aggregates multi-delivery A/B arms, video segment engagement (`cta_clicks / playbacks_at_start`), and test pricing/deadline feasibility.
3. **Offline Creative & Media Analyzer (`data/media_cache.py`, `engine/offline_analyst.py`)**:
   - Extracts real image/video technical metadata (dimensions, aspect ratio, duration, FPS, frame count) locally via OpenCV (`cv2`) into `code/cache/media_descriptions.json` without external APIs.
   - Synthesizes grounded creative recommendations, completed/proposed A/B comparisons, `source_id` citations, and client rationale deterministically from retrieved records (`offline_deterministic` mode).
4. **Verifier (`agent/verifier.py`) & Optional LLM Client (`agent/llm_client.py`)**:
   - Enforces `dataset/output_json.md` schemas, budget reconciliation, cap limits, secondary constraints, and `source_id` citation validity.
   - Defaults to **offline deterministic mode** (`0` external LLM calls, `$0.00` API cost) when no API key is set; optionally supports `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or local `OLLAMA_MODEL`.

## Setup

Python 3.11+ with `opencv-python` (for local media metadata inspection) and `pydantic`:

```bash
pip install -r code/requirements.txt
```

No paid API keys or external network calls are required. (To force offline mode explicitly even if keys exist, pass `--offline` or set `LLM_PROVIDER=offline`.)

## Reproduce `output.csv` and Evaluation Reports

Run from the repository root:

```bash
# 0. Run unit tests
python -m unittest discover -s code/tests -v

# 1. Validate against the 37 worked sample cases
python code/main.py --sample
python code/evaluation/sample_eval.py

# 2. Generate output.csv for all 500 scored requests
python code/main.py

# 3. Run full-run evaluator to produce evaluation/evaluation.md and evaluation/usage_report.md
python code/evaluation/main.py
```

## How Comparisons & Evaluation Work

- **Completed A/B comparisons**: `ab_tests.sqlite` arms are aggregated across all assigned deliveries visible by `as_of`. Multiple simultaneous changes are flagged as confounded so individual elements are not over-credited, and a single-variable follow-up test is proposed.
- **Proposed tests**: Specify `arms`, `varied`, `held_fixed`, and a `decision_rule` tied to the primary metric and secondary limit, plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when test pricing or target dates are supplied.
- **Evaluator (`evaluation/main.py`)**: Independently opens read-only SQLite connections at `as_of` without reusing agent engine code, checks trace retrieval coverage (`scope_ids`, `delivery_ids`), numerically verifies `decision_metrics_json` (`spend_usd`, `qualifying_outcomes`, `primary.value`, `secondary.value`, counts, statuses, and `meets_limit`), verifies budget/cap/shared-cap/optimality/secondary compliance and `source_id` citations, emits warnings when required creative recommendations or test proposals are missing, and writes per-case verdicts to `evaluation/evaluation.md` and token/cost accounting (`0` calls / `$0.000000` in offline mode) to `evaluation/usage_report.md`.

## Reproducibility & Nondeterminism

- In the default `offline_deterministic` mode, **all outputs are 100% deterministic and reproducible** across runs with zero API cost.
- If an external/local LLM provider is optionally enabled, phrasing in `rationale`, `creative_recommendations_json`, and `comparisons_json` can vary slightly across model versions.
