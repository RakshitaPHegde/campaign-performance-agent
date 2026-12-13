"""Main CLI entry point for running the campaign decision agent (offline deterministic or optional LLM)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from agent.llm_client import LLMClient, UsageTracker
from agent.orchestrator import run_single_case
from config import (
    DEFAULT_OUTPUT_CSV,
    MARKETING_REQUESTS_CSV,
    OUTPUT_CSV_COLUMNS,
    SAMPLE_REQUESTS_CSV,
    TRACES_DIR,
    RuntimeConfig,
)
from data.db import DatasetRepository, load_requests
from data.media_cache import MediaCache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the HackerRank Orchestrate campaign agent.")
    parser.add_argument(
        "--input",
        type=Path,
        default=MARKETING_REQUESTS_CSV,
        help="Input requests CSV (default: dataset/marketing_requests.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV path (default: output.csv at repository root)",
    )
    parser.add_argument(
        "--traces-dir",
        type=Path,
        default=TRACES_DIR,
        help="Directory to write per-case JSON traces",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Shortcut to run against dataset/sample_marketing_requests.csv into code/sample_run_output.csv",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force offline deterministic mode with zero external LLM calls",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of requests to run (0 = all)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_csv = SAMPLE_REQUESTS_CSV if args.sample else args.input
    output_csv = (CODE_ROOT / "sample_run_output.csv") if args.sample else args.output
    traces_dir = (CODE_ROOT / "sample_traces") if args.sample else args.traces_dir

    cfg = RuntimeConfig.from_env()
    if args.offline:
        cfg = RuntimeConfig(
            provider="offline",
            model="offline-deterministic",
            vision_model="offline-cv2-metadata",
            temperature=0.0,
            max_workers=cfg.max_workers,
            timeout_sec=cfg.timeout_sec,
        )

    tracker = UsageTracker()
    llm: LLMClient | None = None
    if cfg.provider != "offline":
        llm = LLMClient(cfg, tracker=tracker)

    execution_mode = "offline_deterministic" if cfg.provider == "offline" else f"llm_hybrid:{cfg.provider}/{cfg.model}"
    print(f"Execution mode: {execution_mode}")

    reqs = load_requests(input_csv)
    if args.limit > 0:
        reqs = reqs[: args.limit]

    repo = DatasetRepository()
    media_cache = MediaCache()
    results_by_id: dict[str, dict] = {}

    try:
        workers = 1 if cfg.provider == "offline" else max(1, cfg.max_workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    run_single_case,
                    req=req,
                    repo=repo,
                    llm=llm,
                    media_cache=media_cache,
                    traces_dir=traces_dir,
                ): req.case_id
                for req in reqs
            }
            done = 0
            for fut in as_completed(futures):
                cid = futures[fut]
                row = fut.result()
                results_by_id[cid] = row
                done += 1
                if done % 100 == 0 or done == len(reqs):
                    print(f"Completed {done}/{len(reqs)} cases...")
    finally:
        media_cache.save()
        repo.close()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for req in reqs:
            writer.writerow(results_by_id[req.case_id])

    usage_summary = tracker.summary(len(reqs))
    usage_summary["execution_mode"] = execution_mode
    usage_summary["provider"] = cfg.provider
    usage_summary["model"] = cfg.model
    usage_summary["media_assets_cached"] = len(media_cache._data)
    traces_dir.mkdir(parents=True, exist_ok=True)
    (traces_dir / "run_usage.json").write_text(
        json.dumps(usage_summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(reqs)} rows to {output_csv}")
    print(f"Usage summary: {json.dumps(usage_summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
