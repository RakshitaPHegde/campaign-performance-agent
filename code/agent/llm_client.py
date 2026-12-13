"""Multi-provider LLM client with strict credential checks and token/cost telemetry."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import DEFAULT_MODEL_PRICING_PER_1M, RuntimeConfig


class MissingCredentialsError(RuntimeError):
    """Raised when no usable LLM API credentials are configured in the environment."""


@dataclass
class UsageEvent:
    case_id: str
    purpose: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    estimated_cost_usd: float


@dataclass
class UsageTracker:
    events: list[UsageEvent] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, ev: UsageEvent) -> None:
        with self._lock:
            self.events.append(ev)

    def summary(self, num_requests: int) -> dict[str, Any]:
        by_model: dict[tuple[str, str], dict[str, Any]] = {}
        total_in = 0
        total_out = 0
        total_cost = 0.0
        for e in self.events:
            key = (e.provider, e.model)
            bucket = by_model.setdefault(
                key,
                {
                    "provider": e.provider,
                    "model": e.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += e.input_tokens
            bucket["output_tokens"] += e.output_tokens
            bucket["total_tokens"] += e.input_tokens + e.output_tokens
            bucket["estimated_cost_usd"] += e.estimated_cost_usd
            total_in += e.input_tokens
            total_out += e.output_tokens
            total_cost += e.estimated_cost_usd

        denom = max(1, num_requests)
        return {
            "num_requests": num_requests,
            "total_calls": len(self.events),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "avg_tokens_per_request": round((total_in + total_out) / denom, 2),
            "total_estimated_cost_usd": round(total_cost, 6),
            "avg_cost_per_request_usd": round(total_cost / denom, 6),
            "by_model": [
                {
                    **b,
                    "estimated_cost_usd": round(b["estimated_cost_usd"], 6),
                }
                for b in sorted(by_model.values(), key=lambda x: (x["provider"], x["model"]))
            ],
        }


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price = os.environ.get("LLM_INPUT_PRICE_PER_1M")
    out_price = os.environ.get("LLM_OUTPUT_PRICE_PER_1M")
    if in_price and out_price:
        p_in, p_out = float(in_price), float(out_price)
    else:
        p_in, p_out = DEFAULT_MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
        if p_in == 0.0 and p_out == 0.0:
            for k, v in DEFAULT_MODEL_PRICING_PER_1M.items():
                if k in model:
                    p_in, p_out = v
                    break
    return (input_tokens / 1_000_000.0) * p_in + (output_tokens / 1_000_000.0) * p_out


def _extract_json(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            return json.loads(s[start : end + 1])
        raise


class LLMClient:
    """Wrapper over Gemini, OpenAI, or Anthropic SDKs with strict credential enforcement."""

    def __init__(self, config: RuntimeConfig, tracker: UsageTracker | None = None) -> None:
        self.config = config
        self.tracker = tracker or UsageTracker()
        self._client: Any = None
        self._init_client()

    def _init_client(self) -> None:
        p = self.config.provider
        if p == "offline":
            self._client = None
            return
        if p == "ollama":
            self._client = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            return
        if p == "unconfigured":
            raise MissingCredentialsError(
                "No LLM API key found. Set GEMINI_API_KEY (recommended), OPENAI_API_KEY, or ANTHROPIC_API_KEY."
            )

        if p == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise MissingCredentialsError("LLM_PROVIDER=gemini requires GEMINI_API_KEY or GOOGLE_API_KEY.")
            from google import genai  # type: ignore

            self._client = genai.Client(api_key=api_key)
        elif p == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise MissingCredentialsError("LLM_PROVIDER=openai requires OPENAI_API_KEY.")
            from openai import OpenAI  # type: ignore

            self._client = OpenAI(api_key=api_key)
        elif p == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise MissingCredentialsError("LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY.")
            import anthropic  # type: ignore

            self._client = anthropic.Anthropic(api_key=api_key)
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER: {p}")

    def generate_json(
        self,
        *,
        case_id: str,
        purpose: str,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Call the configured LLM and parse a JSON object response."""
        model = model_override or self.config.model
        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            try:
                raw_text, in_tok, out_tok = self._call_text(
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
                latency_ms = int((time.perf_counter() - t0) * 1000)
                cost = estimate_cost_usd(model, in_tok, out_tok)
                self.tracker.record(
                    UsageEvent(
                        case_id=case_id,
                        purpose=purpose,
                        provider=self.config.provider,
                        model=model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        latency_ms=latency_ms,
                        estimated_cost_usd=cost,
                    )
                )
                return _extract_json(raw_text)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        raise RuntimeError(f"LLM call failed after {max_retries} attempts ({case_id}/{purpose}): {last_err}")

    def inspect_image_or_frames_json(
        self,
        *,
        case_id: str,
        purpose: str,
        prompt: str,
        images: list[tuple[bytes, str]],
        video_bytes: bytes | None = None,
        video_mime: str = "video/mp4",
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Inspect an image or video via the configured multimodal model."""
        model = self.config.vision_model
        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            try:
                raw_text, in_tok, out_tok = self._call_multimodal(
                    model=model,
                    prompt=prompt,
                    images=images,
                    video_bytes=video_bytes,
                    video_mime=video_mime,
                )
                latency_ms = int((time.perf_counter() - t0) * 1000)
                cost = estimate_cost_usd(model, in_tok, out_tok)
                self.tracker.record(
                    UsageEvent(
                        case_id=case_id,
                        purpose=purpose,
                        provider=self.config.provider,
                        model=model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        latency_ms=latency_ms,
                        estimated_cost_usd=cost,
                    )
                )
                return _extract_json(raw_text)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        raise RuntimeError(f"Multimodal call failed ({case_id}/{purpose}): {last_err}")

    def _call_text(self, *, model: str, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        if self.config.provider == "gemini":
            from google.genai import types  # type: ignore

            resp = self._client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.config.temperature,
                    response_mime_type="application/json",
                ),
            )
            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            return resp.text or "{}", in_tok, out_tok

        if self.config.provider == "openai":
            resp = self._client.chat.completions.create(
                model=model,
                temperature=self.config.temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            usage = resp.usage
            return (
                resp.choices[0].message.content or "{}",
                int(getattr(usage, "prompt_tokens", 0) or 0),
                int(getattr(usage, "completion_tokens", 0) or 0),
            )

        if self.config.provider == "anthropic":
            resp = self._client.messages.create(
                model=model,
                max_tokens=2048,
                temperature=self.config.temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return (
                text,
                int(getattr(resp.usage, "input_tokens", 0) or 0),
                int(getattr(resp.usage, "output_tokens", 0) or 0),
            )

        if self.config.provider == "ollama":
            import requests  # type: ignore

            url = f"{self._client}/api/chat"
            payload = {
                "model": model,
                "stream": False,
                "format": "json",
                "options": {"temperature": self.config.temperature},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            r = requests.post(url, json=payload, timeout=self.config.timeout_sec)
            r.raise_for_status()
            data = r.json()
            msg = data.get("message", {}).get("content", "{}")
            return (
                msg,
                int(data.get("prompt_eval_count", 0) or 0),
                int(data.get("eval_count", 0) or 0),
            )

        raise ValueError(f"Unsupported provider: {self.config.provider}")

    def _call_multimodal(
        self,
        *,
        model: str,
        prompt: str,
        images: list[tuple[bytes, str]],
        video_bytes: bytes | None,
        video_mime: str,
    ) -> tuple[str, int, int]:
        if self.config.provider == "gemini":
            from google.genai import types  # type: ignore

            parts: list[Any] = [prompt]
            if video_bytes is not None:
                parts.append(types.Part.from_bytes(data=video_bytes, mime_type=video_mime))
            else:
                for img_bytes, mime in images:
                    parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))
            resp = self._client.models.generate_content(
                model=model,
                contents=parts,
                config=types.GenerateContentConfig(
                    temperature=self.config.temperature,
                    response_mime_type="application/json",
                ),
            )
            usage = getattr(resp, "usage_metadata", None)
            return (
                resp.text or "{}",
                int(getattr(usage, "prompt_token_count", 0) or 0),
                int(getattr(usage, "candidates_token_count", 0) or 0),
            )

        if self.config.provider == "openai":
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img_bytes, mime in images:
                b64 = base64.b64encode(img_bytes).decode("ascii")
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            resp = self._client.chat.completions.create(
                model=model,
                temperature=self.config.temperature,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": content}],
            )
            usage = resp.usage
            return (
                resp.choices[0].message.content or "{}",
                int(getattr(usage, "prompt_tokens", 0) or 0),
                int(getattr(usage, "completion_tokens", 0) or 0),
            )

        if self.config.provider == "anthropic":
            content_a: list[dict[str, Any]] = []
            for img_bytes, mime in images:
                b64 = base64.b64encode(img_bytes).decode("ascii")
                content_a.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime, "data": b64},
                    }
                )
            content_a.append({"type": "text", "text": prompt})
            resp = self._client.messages.create(
                model=model,
                max_tokens=1500,
                temperature=self.config.temperature,
                messages=[{"role": "user", "content": content_a}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return (
                text,
                int(getattr(resp.usage, "input_tokens", 0) or 0),
                int(getattr(resp.usage, "output_tokens", 0) or 0),
            )

        if self.config.provider == "ollama":
            import requests  # type: ignore

            url = f"{self._client}/api/chat"
            payload = {
                "model": model,
                "stream": False,
                "format": "json",
                "options": {"temperature": self.config.temperature},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            r = requests.post(url, json=payload, timeout=self.config.timeout_sec)
            r.raise_for_status()
            data = r.json()
            msg = data.get("message", {}).get("content", "{}")
            return (
                msg,
                int(data.get("prompt_eval_count", 0) or 0),
                int(data.get("eval_count", 0) or 0),
            )

        raise ValueError(f"Unsupported provider: {self.config.provider}")
