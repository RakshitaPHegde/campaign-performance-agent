"""Deterministic budget allocation optimizer respecting scope caps, ad limits, shared caps, and block modes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from data.db import MarketingRequest
from engine.metrics import PlacementEvaluation


@dataclass(frozen=True)
class AllocationResult:
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: float
    shared_cap_applied: dict[str, Any] | None = None


def _clean_amount(val: float) -> int | float:
    rounded = round(val, 2)
    return int(rounded) if abs(rounded - round(rounded)) < 1e-6 else rounded


def parse_shared_ad_cap(question: str, as_of: str) -> dict[str, Any] | None:
    """Parse temporal shared cap across multiple ads, filtering effective dates <= as_of."""
    m_cov = re.search(
        r"shared\s+cap\s+(?:covers|applies\s+to|across)\s+([^.?!]+?)(?:\s+together|\.|!|\?|$)",
        question,
        flags=re.IGNORECASE,
    )
    if not m_cov:
        return None
    ad_ids = sorted(set(re.findall(r"\bad_\d+\b", m_cov.group(1), flags=re.IGNORECASE)))
    if len(ad_ids) < 2:
        return None

    candidates: list[tuple[str, float]] = []
    for m in re.finditer(
        r"shared\s+cap\s+(?:published\s+and\s+)?effective\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
        question,
        flags=re.IGNORECASE,
    ):
        eff_date = m.group(1)
        cap_val = float(m.group(2))
        if eff_date <= as_of:
            candidates.append((eff_date, cap_val))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        eff_date, cap_val = candidates[0]
        return {"ad_ids": ad_ids, "effective_on": eff_date, "max_spend_usd": cap_val}

    # Check if there were only future dated caps (in which case no shared cap is active yet)
    has_future = bool(
        re.search(
            r"shared\s+cap\s+(?:published\s+and\s+)?effective\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})",
            question,
            flags=re.IGNORECASE,
        )
    )
    if has_future:
        return None

    # Fallback: undated shared cap amount
    m_undated = re.search(
        r"shared\s+cap(?:\s+of|\s+is|\s+at)?\s+\$(\d+(?:\.\d+)?)",
        question,
        flags=re.IGNORECASE,
    )
    if m_undated:
        return {"ad_ids": ad_ids, "effective_on": as_of, "max_spend_usd": float(m_undated.group(1))}
    return None


def allocate_budget(
    req: MarketingRequest,
    evaluations: list[PlacementEvaluation],
) -> AllocationResult:
    """Compute optimal deterministic budget allocations for eligible passing placements."""
    budget = float(req.budget_usd)
    if budget <= 0:
        return AllocationResult(allocations=[], unallocated_budget_usd=0)

    shared_cap = parse_shared_ad_cap(req.question, req.as_of)

    candidates = [e for e in evaluations if e.eligible_to_fund]
    if not candidates:
        return AllocationResult(
            allocations=[],
            unallocated_budget_usd=_clean_amount(budget),
            shared_cap_applied=shared_cap,
        )

    # Check if this request uses mutually exclusive indivisible blocks or full-budget alternatives.
    shared_ad_ids = set(shared_cap["ad_ids"]) if shared_cap else set()
    shared_cap_limit = float(shared_cap["max_spend_usd"]) if shared_cap else None
    block_candidates = [e for e in candidates if e.block_mode is not None and e.block_price_usd is not None]
    if block_candidates:
        feasible = [
            e
            for e in block_candidates
            if e.block_price_usd is not None
            and e.block_price_usd <= budget + 1e-6
            and (e.effective_cap_usd is None or e.block_price_usd <= e.effective_cap_usd + 1e-6)
            and (shared_cap_limit is None or e.ad_id not in shared_ad_ids or e.block_price_usd <= shared_cap_limit + 1e-6)
        ]
        if not feasible:
            return AllocationResult(
                allocations=[],
                unallocated_budget_usd=_clean_amount(budget),
                shared_cap_applied=shared_cap,
            )

        if req.objective == "net_value":
            feasible.sort(
                key=lambda e: (
                    -(e.projected_net_value_usd if e.projected_net_value_usd is not None else -1e18),
                    -(e.efficiency_per_dollar or 0.0),
                    e.scope["scope_id"],
                    e.ad_id,
                )
            )
        else:
            feasible.sort(
                key=lambda e: (
                    -(e.projected_outcomes if e.projected_outcomes is not None else -1),
                    -(e.efficiency_per_dollar or 0.0),
                    e.scope["scope_id"],
                    e.ad_id,
                )
            )

        best = feasible[0]
        amt = float(best.block_price_usd or 0.0)
        unalloc = max(0.0, budget - amt)
        return AllocationResult(
            allocations=[
                {
                    "ad_variant_id": best.ad_id,
                    "scope": {"scope_id": best.scope["scope_id"]},
                    "allocation_usd": _clean_amount(amt),
                }
            ],
            unallocated_budget_usd=_clean_amount(unalloc),
            shared_cap_applied=shared_cap,
        )

    # Standard greedy marginal-efficiency allocation across (ad_id, scope_id) pairs.
    # Respects per-scope max_spend_usd, per-(ad_id, scope_id) active ad_limits, and any shared ad-pair cap.
    candidates.sort(
        key=lambda e: (
            -(e.efficiency_per_dollar or 0.0),
            -(e.qualifying_outcomes or 0),
            e.scope["scope_id"],
            e.ad_id,
        )
    )

    remaining_budget = budget
    remaining_scope_cap: dict[str, float] = {}
    for e in candidates:
        sid = e.scope["scope_id"]
        if sid not in remaining_scope_cap:
            sc = e.scope["max_spend_usd"]
            remaining_scope_cap[sid] = float(sc) if sc is not None else budget

    remaining_shared_cap = float(shared_cap["max_spend_usd"]) if shared_cap else None
    shared_ad_ids = set(shared_cap["ad_ids"]) if shared_cap else set()

    allocations: list[dict[str, Any]] = []
    for e in candidates:
        if remaining_budget <= 1e-6:
            break
        sid = e.scope["scope_id"]
        s_rem = remaining_scope_cap.get(sid, 0.0)
        if s_rem <= 1e-6:
            continue

        ad_cap = (
            float(e.active_ad_limit["max_spend_usd"])
            if e.active_ad_limit and e.active_ad_limit["max_spend_usd"] is not None
            else budget
        )
        cap_candidates = [remaining_budget, s_rem, ad_cap]
        if remaining_shared_cap is not None and e.ad_id in shared_ad_ids:
            cap_candidates.append(remaining_shared_cap)

        alloc = min(cap_candidates)
        if alloc <= 1e-6:
            continue

        allocations.append(
            {
                "ad_variant_id": e.ad_id,
                "scope": {"scope_id": sid},
                "allocation_usd": _clean_amount(alloc),
            }
        )
        remaining_budget -= alloc
        remaining_scope_cap[sid] = max(0.0, s_rem - alloc)
        if remaining_shared_cap is not None and e.ad_id in shared_ad_ids:
            remaining_shared_cap = max(0.0, remaining_shared_cap - alloc)

    return AllocationResult(
        allocations=allocations,
        unallocated_budget_usd=_clean_amount(max(0.0, remaining_budget)),
        shared_cap_applied=shared_cap,
    )
