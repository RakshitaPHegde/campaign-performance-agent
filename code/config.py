"""Central configuration for the campaign decision agent and evaluator."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"

MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"

DEFAULT_OUTPUT_CSV = REPO_ROOT / "output.csv"
CODE_DIR = REPO_ROOT / "code"
TRACES_DIR = CODE_DIR / "traces"
CACHE_DIR = CODE_DIR / "cache"
MEDIA_CACHE_PATH = CACHE_DIR / "media_descriptions.json"
EVALUATION_DIR = CODE_DIR / "evaluation"
EVALUATION_MD = EVALUATION_DIR / "evaluation.md"
USAGE_REPORT_MD = EVALUATION_DIR / "usage_report.md"

SQLITE_FILES = {
    "ads": DATASET_DIR / "ads.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

OUTPUT_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

# Approximate USD per 1M tokens for optional online LLM usage reporting.
DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "offline-deterministic": (0.0, 0.0),
    "ollama": (0.0, 0.0),
}


@dataclass(frozen=True)
class RuntimeConfig:
    """Flexible runtime settings supporting offline deterministic mode by default or optional LLM providers."""

    provider: str
    model: str
    vision_model: str
    temperature: float
    max_workers: int
    timeout_sec: int

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
        if not provider:
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                provider = "gemini"
            elif os.environ.get("OPENAI_API_KEY"):
                provider = "openai"
            elif os.environ.get("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif os.environ.get("OLLAMA_MODEL"):
                provider = "ollama"
            else:
                provider = "offline"

        default_model = {
            "offline": "offline-deterministic",
            "gemini": "gemini-2.5-flash",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-sonnet-latest",
            "ollama": os.environ.get("OLLAMA_MODEL", "llama3.1").strip() or "llama3.1",
        }.get(provider, "offline-deterministic")

        model = os.environ.get("LLM_MODEL", default_model).strip() or default_model
        vision_model = os.environ.get("LLM_VISION_MODEL", model).strip() or model
        temperature = float(os.environ.get("LLM_TEMPERATURE", "0.0"))
        max_workers = int(os.environ.get("AGENT_MAX_WORKERS", "4"))
        timeout_sec = int(os.environ.get("LLM_TIMEOUT_SEC", "90"))
        return cls(
            provider=provider,
            model=model,
            vision_model=vision_model,
            temperature=temperature,
            max_workers=max_workers,
            timeout_sec=timeout_sec,
        )
