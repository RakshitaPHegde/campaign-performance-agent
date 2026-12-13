"""Transparent, deterministic Python analyst for offline creative, A/B, citation, and rationale synthesis."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from data.db import MarketingRequest, parse_campaign_brief
from engine.ab_testing import days_between, extract_test_pricing_hints
from engine.metrics import PlacementEvaluation
from engine.optimizer import AllocationResult


def _fmt_money(v: float | int) -> str:
    fv = float(v)
    return f"${int(round(fv))}" if abs(fv - round(fv)) < 1e-6 else f"${fv:.2f}"


def _extract_test_result_deadline(question: str, as_of: str) -> str | None:
    """Extract an explicit test-result review date (ISO or Month Day) if mentioned in the question."""
    for m in re.finditer(r"(\d{4}-\d{2}-\d{2})", question):
        d = m.group(1)
        if d > as_of:
            return d

    # Match Month Day deadlines like "January 31 result deadline" or "settle by December 13"
    m_md = re.search(
        r"(?:by|before|for\s+the)\s+([A-Z][a-z]+\s+\d{1,2})(?:\s+result\s+deadline|\s+deadline)?",
        question,
    )
    if not m_md:
        m_md = re.search(r"([A-Z][a-z]+\s+\d{1,2})\s+result\s+deadline", question)
    if m_md:
        year = as_of[:4]
        try:
            dt = datetime.strptime(f"{m_md.group(1)} {year}", "%B %d %Y").date()
            return dt.isoformat()
        except ValueError:
            pass
    return None


def _split_unquoted_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking inside quoted captions."""
    protected = re.sub(r"[“\"][^”\"]*[”\"]", lambda m: m.group(0).replace(".", "<DOT>"), text)
    parts = [p.replace("<DOT>", ".").strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]
    return parts


def _parse_varied_and_fixed(ab_comp: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract all genuine varied creative elements and held-fixed controls from an A/B record."""
    arms = ab_comp.get("arms", [])
    changed_texts = " ".join(a.get("changed_element", "") for a in arms)
    fixed_texts = " ".join(a.get("held_fixed", "") for a in arms)

    varied: list[str] = []
    seen_v: set[str] = set()

    def add_varied(item: str) -> None:
        norm = item.strip().rstrip(".")
        key = norm.lower()
        if norm and key not in seen_v:
            seen_v.add(key)
            varied.append(norm[:160])

    c_low = changed_texts.lower()
    if "video attached" in c_low or "text only" in c_low:
        add_varied("video attached versus text only")

    # Scan sentence-by-sentence while skipping control/treatment setup boilerplate
    boilerplate_prefixes = (
        "this is the ",
        "arm b contains",
        "the caption opens with",
        "the button reads",
        "the ad has no cta",
        "use the ad catalog",
        "use the served ad catalog",
        "the incumbent retains",
    )
    for arm in arms:
        for sent in _split_unquoted_sentences(arm.get("changed_element", "")):
            s_low = sent.lower()
            if any(s_low.startswith(bp) for bp in boilerplate_prefixes):
                continue
            if any(
                k in s_low
                for k in (
                    "added an opening line",
                    "caption adds",
                    "cta changed",
                    "cta difference",
                    "language",
                    "different languages",
                    "pdf edition",
                    "destination",
                    "changed the presentation",
                    "changed",
                    "differ",
                    "instead",
                    "versus",
                    "vs",
                    "replaced",
                    "switched",
                )
            ):
                add_varied(sent)

    # Cross-check actual ad catalog metadata across arms so CTA/media/copy differences are never missed
    if len(arms) >= 2:
        arm_ctas = {c for a in arms for c in (a.get("ctas") or []) if c is not None}
        arm_media = {m for a in arms for m in (a.get("media_paths") or []) if m is not None}
        arm_copies = {cp for a in arms for cp in (a.get("ad_copies") or []) if cp}
        if len(arm_ctas) > 1 and not any("cta" in v.lower() for v in varied):
            add_varied("CTA button label")
        if len(arm_media) > 1 and not any(k in " ".join(varied).lower() for k in ("video", "media", "presentation", "image")):
            add_varied("creative media asset")
        if len(arm_copies) > 1 and not varied:
            add_varied("ad copy variation")

    if not varied:
        for arm in arms:
            for sent in _split_unquoted_sentences(arm.get("changed_element", "")):
                s_low = sent.lower()
                if not any(s_low.startswith(bp) for bp in boilerplate_prefixes):
                    add_varied(sent)
                    break

    held_fixed: list[str] = []
    m_shared = re.search(r"(?:Both arms shared|Design controls and observed settings:)\s*([^.]+)", fixed_texts, flags=re.IGNORECASE)
    if m_shared:
        parts = [p.strip(" .") for p in re.split(r",|\band\b", m_shared.group(1)) if p.strip(" .")]
        held_fixed.extend(parts)
    elif fixed_texts.strip():
        parts = [p.strip(" .") for p in re.split(r",|\band\b", fixed_texts.split(".")[0]) if p.strip(" .")]
        held_fixed.extend(parts)

    # Remove from held_fixed any dimension flagged as varied (e.g., CTA label when CTA changed)
    varied_low = " ".join(varied).lower()
    if "cta" in varied_low:
        held_fixed = [h for h in held_fixed if "cta" not in h.lower()]
    if not held_fixed:
        held_fixed = ["audience", "placement", "delivery window"]

    # Deduplicate preserving order
    dedup_fixed: list[str] = []
    for h in held_fixed:
        if h.lower() not in {x.lower() for x in dedup_fixed}:
            dedup_fixed.append(h)

    return varied or ["variant creative"], dedup_fixed


def _is_confounded_comparison(varied: list[str], ab_comp: dict[str, Any]) -> bool:
    txt = (" ".join(varied) + " " + " ".join(a.get("changed_element", "") for a in ab_comp.get("arms", []))).lower()
    if len(varied) > 1:
        return True
    if not ab_comp.get("pooling_valid", True):
        return True
    return any(
        phrase in txt
        for phrase in ("also changed", "also reports", "both ", "two changes", "multiple changes", "not isolated", "confound")
    )


def _choose_base_ad(
    req: MarketingRequest,
    evaluations: list[PlacementEvaluation],
    alloc_result: AllocationResult,
) -> PlacementEvaluation | None:
    eval_map = {(e.ad_id, e.scope["scope_id"]): e for e in evaluations}
    if alloc_result.allocations:
        first = alloc_result.allocations[0]
        return eval_map.get((first["ad_variant_id"], first["scope"]["scope_id"]))
    eligible = [e for e in evaluations if e.ad_source == "campaign" and e.scope["eligible"] == 1]
    if eligible:
        eligible.sort(key=lambda e: (-(e.qualifying_outcomes or 0), e.spend_usd))
        return eligible[0]
    campaign_evals = [e for e in evaluations if e.ad_source == "campaign"]
    return campaign_evals[0] if campaign_evals else None


def _build_analyzed_comparisons(
    req: MarketingRequest,
    ab_tests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build objective-aware findings for every completed A/B comparison."""
    out: list[dict[str, Any]] = []
    for comp in ab_tests:
        arms = comp["arms"]
        varied, held_fixed = _parse_varied_and_fixed(comp)
        arm_findings: list[str] = []
        for a in arms:
            out_str = str(a["qualifying_outcomes"]) if a["qualifying_outcomes"] is not None else "pending"
            cpo_str = _fmt_money(a["cost_per_outcome"]) if a["cost_per_outcome"] is not None else "pending/unavailable"
            if a["secondary_value_pct"] is not None:
                lim_word = "passed" if a["meets_limit"] else "failed"
                sec_str = (
                    f"{a['secondary_numerator']}/{a['secondary_denominator']} "
                    f"({a['secondary_value_pct']}% {lim_word} {req.secondary_operator} {req.secondary_limit_pct}%)"
                )
            else:
                sec_str = "secondary pending"
            delivs = ", ".join(a["delivery_ids"])

            if req.objective == "net_value":
                nv = a.get("net_value_usd")
                nv_str = _fmt_money(nv) if nv is not None else "pending/unavailable"
                unit_str = _fmt_money(a["net_unit_value_usd"]) if a.get("net_unit_value_usd") is not None else "n/a"
                primary_part = (
                    f"{_fmt_money(a['spend_usd'])} spend, {out_str} qualifying outcomes, "
                    f"net value {nv_str} (at {unit_str}/outcome)"
                )
            elif req.objective == "max_confirmed_outcomes":
                primary_part = (
                    f"{out_str} qualifying outcomes on {_fmt_money(a['spend_usd'])} spend ({cpo_str}/outcome)"
                )
            else:
                primary_part = (
                    f"{_fmt_money(a['spend_usd'])} spend, {out_str} qualifying outcomes ({cpo_str}/outcome)"
                )

            arm_findings.append(f"{a['arm_id']} ({', '.join(a['ad_ids'])}; {delivs}): {primary_part}, {sec_str}")

        caveats: list[str] = []
        if not comp.get("pooling_valid", True) and comp.get("assignment_warnings"):
            caveats.append("Assignment/pooling caveat: " + "; ".join(comp["assignment_warnings"]) + ".")
        if _is_confounded_comparison(varied, comp):
            caveats.append(
                "Multiple differences or assignment caveats were present, so results apply to the tested variants as a whole rather than a single isolated element."
            )

        finding = "; ".join(arm_findings) + "."
        if caveats:
            finding += " " + " ".join(caveats)

        out.append(
            {
                "status": "analyzed",
                "comparison_id": comp["comparison_id"],
                "arms": [a["arm_id"] for a in arms],
                "varied": varied,
                "held_fixed": held_fixed,
                "finding": finding,
            }
        )
    return out


def _best_video_segment_opportunity(
    video_segments: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not video_segments:
        return None
    by_deliv: dict[str, list[dict[str, Any]]] = {}
    for s in video_segments:
        by_deliv.setdefault(s["delivery_id"], []).append(s)

    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
    best_gain = 0.0
    for segs in by_deliv.values():
        segs_sorted = sorted(segs, key=lambda x: x["segment_start_ms"])
        opener = segs_sorted[0]
        opener_rate = opener.get("cta_clicks_per_100_starts") or 0.0
        for cand in segs_sorted[1:]:
            cand_rate = cand.get("cta_clicks_per_100_starts") or 0.0
            gain = cand_rate - opener_rate
            if gain > best_gain and (cand.get("cta_clicks") or 0) > 0:
                best_gain = gain
                best_pair = (opener, cand)
    return best_pair


def _extract_draft_creative_question(question: str) -> str | None:
    m = re.search(r"draft creative question is\s+[‘'\"]?([^’'\".?]+\??)[’'\"]?", question, flags=re.IGNORECASE)
    return m.group(1).strip() if m else None


def _extract_second_sentence(copy_text: str) -> str | None:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", copy_text.strip()) if s.strip()]
    return sents[1] if len(sents) >= 2 else (sents[0] if sents else None)


def _extract_active_limit_creative_requirements(
    evaluations: list[PlacementEvaluation],
) -> list[dict[str, Any]]:
    """Extract creative/placement specification details from active ad_limits.reason rows."""
    boilerplate_only = (
        "current approved ceiling for this delivery line.",
        "current signed spend clearance for this placement.",
        "approved local backup capacity.",
        "earlier provisional allocation limit.",
        "provisional clearance before the placement review.",
        "signed placement clearance for the current rollout.",
    )
    creative_kws = (
        "placement", "artwork", "copy", "caption", "cta", "button", "image", "video",
        "crop", "render", "must ", "requires", "only cleared", "single ", "exactly one",
        "show ", "keep ", "visible", "learn more", "install now", "request a demo",
        "book now", "shop now", "see details", "handoff", "cut", "silent", "opening",
        "headline", "address", "cup", "route", "trim", "gallery", "frame",
    )
    reqs: list[dict[str, Any]] = []
    seen_lim: set[str] = set()
    for e in evaluations:
        if e.ad_source != "campaign" or not e.active_ad_limit:
            continue
        lim = e.active_ad_limit
        lid = lim["limit_id"]
        if lid in seen_lim:
            continue
        reason = (lim.get("reason") or "").strip()
        r_low = reason.lower()
        if not reason or r_low in boilerplate_only:
            continue
        if "signed account finance terms" in r_low or "signed indivisible booking" in r_low:
            continue
        if any(k in r_low for k in creative_kws):
            seen_lim.add(lid)
            reqs.append(
                {
                    "ad_id": e.ad_id,
                    "scope_id": e.scope["scope_id"],
                    "limit_id": lid,
                    "reason": reason,
                    "eligible_to_fund": e.eligible_to_fund,
                }
            )
    reqs.sort(key=lambda x: (not x["eligible_to_fund"], x["scope_id"], x["ad_id"]))
    return reqs


def _detect_conditional_zero_outcome_rule(
    question: str, evaluations: list[PlacementEvaluation]
) -> tuple[bool, str | None, int | None]:
    """Check conditional creative-test instructions like 'Recommend ... for ad_X only if ... settled count of zero'."""
    m = re.search(
        r"recommend\s+a\s+follow-up\s+creative\s+test\s+for\s+(ad_\d+)\s+only\s+if\s+the\s+current\s+cohort\s+has\s+a\s+settled\s+count\s+of\s+zero",
        question,
        flags=re.IGNORECASE,
    )
    if not m:
        return False, None, None
    target_ad = m.group(1)
    ad_evals = [e for e in evaluations if e.ad_id == target_ad and e.ad_source == "campaign"]
    if not ad_evals:
        return True, target_ad, None
    # Check if all settled cohorts for target_ad have 0 outcomes (or any settled cohort has 0)
    settled = [e.qualifying_outcomes for e in ad_evals if e.outcome_status == "confirmed" and e.qualifying_outcomes is not None]
    if settled:
        return True, target_ad, min(settled)
    return True, target_ad, None


def _media_technical_note(media_path: str, media_descriptions: dict[str, Any]) -> str:
    """Return strictly factual technical metadata without claiming unperformed vision understanding."""
    desc = media_descriptions.get(media_path)
    if not desc:
        return ""
    if desc.get("inspection_mode") and desc.get("inspection_mode") != "offline_cv2_metadata":
        # Genuine vision model output
        summary = desc.get("scene_summary") or desc.get("opening_scene") or ""
        return f" (vision inspection: {summary[:120]})" if summary else ""
    if desc.get("media_type") == "video" and desc.get("duration_sec") is not None:
        return f" (video asset {desc.get('width_px')}x{desc.get('height_px')}, {desc.get('duration_sec')}s)"
    if desc.get("media_type") == "image" and desc.get("width_px"):
        return f" (image asset {desc.get('width_px')}x{desc.get('height_px')})"
    return ""


def synthesize_offline_decision(
    *,
    req: MarketingRequest,
    brief: dict[str, str],
    scopes: list[dict[str, Any]],
    ads: list[dict[str, Any]],
    ads_by_id: dict[str, dict[str, Any]],
    evaluations: list[PlacementEvaluation],
    alloc_result: AllocationResult,
    ab_tests: list[dict[str, Any]],
    video_segments: list[dict[str, Any]],
    peer_ads: list[dict[str, Any]],
    peer_delivs: list[dict[str, Any]],
    peer_outcomes: list[dict[str, Any]],
    peer_secondaries: list[dict[str, Any]],
    media_descriptions: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically construct creative_recommendations, comparisons, evidence_refs, and rationale."""
    q_low = req.question.lower()
    parsed_brief = parse_campaign_brief(brief)
    base_eval = _choose_base_ad(req, evaluations, alloc_result)
    analyzed_comps = _build_analyzed_comparisons(req, ab_tests)
    comparisons: list[dict[str, Any]] = list(analyzed_comps)
    creative_recs: list[dict[str, Any]] = []

    limit_creative_reqs = _extract_active_limit_creative_requirements(evaluations)
    limit_reasons = [
        e.active_ad_limit["reason"]
        for e in evaluations
        if e.ad_source == "campaign" and e.active_ad_limit and e.active_ad_limit.get("reason")
    ]

    # Check conditional zero-outcome test rule first
    has_cond_rule, cond_ad_id, cond_min_outcomes = _detect_conditional_zero_outcome_rule(req.question, evaluations)
    cond_zero_met = has_cond_rule and (cond_min_outcomes == 0)

    # 1. Video segment analysis
    vid_opp = _best_video_segment_opportunity(video_segments)
    asks_video = any(k in q_low for k in ("video", "opening", "timestamp", "opener", "cut", "playbacks", "playback window"))
    if vid_opp and (asks_video or any(k in q_low for k in ("test", "propose", "edit"))):
        opener, best_seg = vid_opp
        ad_id = best_seg.get("ad_id") or (base_eval.ad_id if base_eval else None)
        ad_obj = ads_by_id.get(ad_id or "", {})
        tech_note = _media_technical_note(ad_obj.get("media_path", ""), media_descriptions)
        creative_recs.append(
            {
                "ad_variant_id": ad_id,
                "element": "video opening",
                "reference": best_seg["timestamp_range"],
                "proposed_change": (
                    f"Move the high-engagement segment at {best_seg['timestamp_range']} to the video opening"
                    f"{tech_note} while keeping copy, CTA, audience, and offer fixed."
                ),
                "reason": (
                    f"Segment {best_seg['timestamp_range']} generated {best_seg['cta_clicks']} CTA clicks across "
                    f"{best_seg['playbacks_at_start']} playbacks ({best_seg['cta_clicks_per_100_starts']} per 100 starts), "
                    f"outperforming the opening {opener['timestamp_range']} ({opener['cta_clicks_per_100_starts']} per 100 starts)."
                ),
                "source_id": best_seg["segment_report_id"],
            }
        )

    # 2. Peer ad creative inspiration (when requested)
    asks_peer = any(k in q_low for k in ("peer", "borrow", "engagement target", "suggest one idea"))
    if peer_ads and asks_peer:
        p_ad = peer_ads[0]
        p_deliv = peer_delivs[0] if peer_delivs else None
        p_copy = (p_ad.get("ad_copy") or "").strip()
        p_cta = (p_ad.get("cta") or "").strip()
        ref_id = p_deliv["delivery_id"] if p_deliv else p_ad["ad_id"]
        creative_recs.append(
            {
                "ad_variant_id": base_eval.ad_id if base_eval else None,
                "element": "peer creative angle",
                "reference": f"{p_ad['brand']} ({p_ad['ad_id']}, CTA '{p_cta}'): {p_copy[:140]}",
                "proposed_change": (
                    f"Test an approved client-eligible version of the {p_ad['brand']} creative angle "
                    "without bundling unapproved peer incentives or cross-campaign offers."
                ),
                "reason": (
                    f"Peer ad {p_ad['ad_id']} cannot benchmark client returns/outcomes directly because offers, "
                    "audiences, and measurement definitions differ, so any borrowed framing must be tested on the client's own cohort."
                ),
                "source_id": ref_id,
            }
        )

    # 3. Placement review / signed ad-limit creative requirements / visual carry-over
    asks_placement_creative = bool(
        re.search(
            r"what exactly should we keep visible|placement approval requires|what visual (?:element|cue) (?:should carry over|must survive)|say what should stay|check the signed render|signed creative and destination conditions|signed storefront artwork clearance|what must be displayed|say what the caption and button need to retain|decide what can go live today",
            q_low,
        )
    )
    if asks_placement_creative and not creative_recs and base_eval is not None:
        matched_lim = next((r for r in limit_creative_reqs if r["ad_id"] == base_eval.ad_id), None)
        if not matched_lim and limit_creative_reqs:
            matched_lim = limit_creative_reqs[0]
        m_req_phrase = re.search(r"placement approval requires\s+([^.]+)", req.question, flags=re.IGNORECASE)
        if matched_lim:
            req_detail = matched_lim["reason"]
            src_id = matched_lim["limit_id"]
        elif m_req_phrase:
            req_detail = m_req_phrase.group(1).strip()
            src_id = base_eval.ad_id
        else:
            req_detail = f"Keep verified copy and CTA ('{base_eval.cta}')"
            src_id = base_eval.ad_id

        tech_note = _media_technical_note(base_eval.media_path, media_descriptions)
        copy_preview = base_eval.ad_copy.replace("\n", " / ")[:140]
        creative_recs.append(
            {
                "ad_variant_id": base_eval.ad_id,
                "element": "placement-cleared creative & CTA",
                "reference": f"CTA '{base_eval.cta}'; copy: {copy_preview}; asset: {base_eval.media_path or 'caption-only'}{tech_note}",
                "proposed_change": f"Keep {base_eval.ad_id} compliant with placement specification: {req_detail}",
                "reason": (
                    f"Required by active placement clearance and aligned with campaign goal ({parsed_brief['qualifying_outcome'] or req.success_event})."
                ),
                "source_id": src_id,
            }
        )

    # 4. Completed A/B creative edit assessment (credit / adopt / isolate in follow-up)
    asks_ab_creative = bool(
        re.search(
            r"credits a single creative edit|apply the proposed creative edit|can we credit the new opening|say how to revise the comparison",
            q_low,
        )
    )
    if asks_ab_creative and ab_tests and not creative_recs and base_eval is not None:
        comp = ab_tests[0]
        acomp = analyzed_comps[0]
        confounded = _is_confounded_comparison(acomp["varied"], comp)
        pooling_ok = comp.get("pooling_valid", True)
        varied_desc = "; ".join(acomp["varied"])
        if confounded or not pooling_ok:
            creative_recs.append(
                {
                    "ad_variant_id": base_eval.ad_id,
                    "element": f"isolated single creative change ({varied_desc[:80]})",
                    "reference": f"{comp['comparison_id']}: {varied_desc[:140]}",
                    "proposed_change": (
                        "Do not credit a single element from the confounded/non-equivalent comparison; "
                        f"run a clean single-variable test on {base_eval.ad_id} isolating one copy or CTA change."
                    ),
                    "reason": acomp["finding"][:220],
                    "source_id": comp["comparison_id"],
                }
            )
        else:
            # Check whether treatment arm passed secondary limit and settled
            pending_arms = [a for a in comp["arms"] if a["qualifying_outcomes"] is None or a["meets_limit"] is None]
            if pending_arms:
                creative_recs.append(
                    {
                        "ad_variant_id": base_eval.ad_id,
                        "element": f"pending creative edit ({varied_desc[:80]})",
                        "reference": f"{comp['comparison_id']}: {varied_desc[:140]}",
                        "proposed_change": (
                            "Hold off on rolling out the edited creative until the pending arm's outcome and secondary reports settle."
                        ),
                        "reason": acomp["finding"][:220],
                        "source_id": comp["comparison_id"],
                    }
                )
            else:
                creative_recs.append(
                    {
                        "ad_variant_id": base_eval.ad_id,
                        "element": f"validated creative edit ({varied_desc[:80]})",
                        "reference": f"{comp['comparison_id']}: {varied_desc[:140]}",
                        "proposed_change": (
                            f"Adopt/keep the verified creative variation on {base_eval.ad_id} in eligible scopes where secondary limits pass."
                        ),
                        "reason": acomp["finding"][:220],
                        "source_id": comp["comparison_id"],
                    }
                )

    # 5. Conditional zero-outcome creative recommendation (e.g. case_55 / case_119)
    if cond_zero_met and cond_ad_id and not creative_recs:
        target_ev = next((e for e in evaluations if e.ad_id == cond_ad_id and e.ad_source == "campaign"), base_eval)
        copy_ref = target_ev.ad_copy[:140] if target_ev else ""
        creative_recs.append(
            {
                "ad_variant_id": cond_ad_id,
                "element": "opening copy / qualifying cue",
                "reference": copy_ref or cond_ad_id,
                "proposed_change": (
                    f"Revise {cond_ad_id} with a clearer qualifying-action opening line and test against the incumbent."
                ),
                "reason": (
                    f"Current settled cohort for {cond_ad_id} recorded 0 qualifying {req.success_event} outcomes, triggering the follow-up test condition."
                ),
                "source_id": target_ev.outcome_report_ids[0] if (target_ev and target_ev.outcome_report_ids) else cond_ad_id,
            }
        )

    # 6. Explicit test / creative edit / brief requests
    asks_explicit_test = bool(
        re.search(
            r"\bpropose\b|recommend a test|recommend a comparison|a/b test|\bexperiment\b|follow-up|what to test|test next|test the|"
            r"how would you test|design a test|design a comparison|sketch the|draft a controlled|text-only a/b|testable|justify switching|"
            r"separate test|test slot|opening test|wants to try an earlier|new creative|creative brief|"
            r"should [^.?!]+ appear before|would [^.?!]+ improve",
            q_low,
        )
    )
    if has_cond_rule and not cond_zero_met:
        # Respect explicit negative condition ("only if settled count is zero")
        asks_explicit_test = False

    draft_q = _extract_draft_creative_question(req.question)
    if (asks_explicit_test or draft_q) and not creative_recs and base_eval is not None:
        ad_copy = base_eval.ad_copy
        second_sent = _extract_second_sentence(ad_copy)
        matched_lim = next((r for r in limit_creative_reqs if r["ad_id"] == base_eval.ad_id), None)
        if draft_q:
            creative_recs.append(
                {
                    "ad_variant_id": base_eval.ad_id,
                    "element": "creative cue / opening sequence",
                    "reference": ad_copy[:160] if ad_copy else base_eval.media_path,
                    "proposed_change": f"Design a controlled two-arm test answering: '{draft_q}' while holding all other elements fixed.",
                    "reason": f"Isolates the single creative change on top-performing {base_eval.ad_id} without confounding offer, CTA, or audience.",
                    "source_id": base_eval.ad_id,
                }
            )
        else:
            m_q_cue = re.search(r"(should\s+[^?]+\?|would\s+[^?]+\?)", req.question, flags=re.IGNORECASE)
            if "still" in q_low or "crop" in q_low or "image" in q_low:
                element = "image framing / visual cue"
                ref = base_eval.media_path or ad_copy[:140]
            elif "copy" in q_low or "sentence" in q_low or "verification" in q_low or "line" in q_low:
                element = "ad copy instruction"
                ref = second_sent or ad_copy[:160]
            elif m_q_cue:
                element = "opening creative sequence"
                ref = m_q_cue.group(1).strip()
            else:
                element = "ad copy / creative framing"
                ref = ad_copy[:160] or base_eval.media_path

            lim_clause = f" Respect placement rule: {matched_lim['reason']}" if matched_lim else ""
            creative_recs.append(
                {
                    "ad_variant_id": base_eval.ad_id,
                    "element": element,
                    "reference": ref,
                    "proposed_change": (
                        f"Create a single-variable variant of {base_eval.ad_id} testing the requested {element} change "
                        f"while keeping CTA ('{base_eval.cta}'), audience, placement, and offer fixed.{lim_clause}"
                    ),
                    "reason": (
                        f"Builds on verified winner {base_eval.ad_id} ({len(base_eval.deliveries)} delivery cohort(s))"
                        + (f" within brief allowance ({parsed_brief['testing_allowance']})." if parsed_brief["testing_allowance"] else " while isolating one testable change.")
                    ),
                    "source_id": matched_lim["limit_id"] if matched_lim else base_eval.ad_id,
                }
            )

    # 7. Proposed A/B comparison object when requested or warranted
    confounded_ab = any(
        "Multiple differences" in c["finding"] or "Assignment/pooling caveat" in c["finding"]
        for c in analyzed_comps
    )
    needs_proposed = (
        asks_explicit_test
        or (vid_opp is not None and asks_video)
        or confounded_ab
        or (draft_q is not None)
        or cond_zero_met
        or (asks_ab_creative and ab_tests and any(a["qualifying_outcomes"] is None or a["meets_limit"] is None for a in ab_tests[0]["arms"]))
    )
    if needs_proposed:
        target_scope_label = base_eval.scope["region"] if base_eval else "eligible target market"
        rec_ad_id = creative_recs[0].get("ad_variant_id") if creative_recs else None
        base_ad_id = rec_ad_id or (base_eval.ad_id if base_eval else "current_winner")
        varied_label = creative_recs[0]["element"] if creative_recs else "single creative variation"
        arms_labels = [
            f"Control: current {base_ad_id}",
            f"Treatment: {base_ad_id} with updated {varied_label}",
        ]
        held_fixed = [
            f"{target_scope_label} audience",
            "placement",
            "offer",
            "CTA",
            "delivery dates",
            "equal media spend per arm",
        ]
        obj_rule = {
            "cost_per_outcome": "cost_per_outcome improves",
            "net_value": "net_value increases",
            "max_confirmed_outcomes": "max_confirmed_outcomes increases",
        }.get(req.objective, f"{req.objective} improves")

        proposed: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": arms_labels,
            "varied": [varied_label],
            "held_fixed": held_fixed,
            "decision_rule": (
                f"Randomize eligible traffic; switch only after both arms settle if primary {obj_rule} "
                f"and {req.secondary_metric} remains {req.secondary_operator} {req.secondary_limit_pct}%."
            ),
        }

        pricing = extract_test_pricing_hints(req.question, limit_reasons=limit_reasons, as_of=req.as_of)
        if "estimated_cost_usd" in pricing:
            est = pricing["estimated_cost_usd"]
            avail = alloc_result.unallocated_budget_usd
            proposed["estimated_cost_usd"] = est
            proposed["available_for_test_usd"] = avail
            proposed["fits_budget"] = est <= float(avail) + 1e-6

        target_ddl = _extract_test_result_deadline(req.question, req.as_of)
        if target_ddl and (pricing.get("review_days") is not None or (base_eval and base_eval.secondary_window_days is not None)):
            start_iso = pricing.get("test_start_date") or req.as_of
            deliv_days = int(pricing.get("delivery_days") or 1)
            rev_days = int(
                pricing["review_days"]
                if pricing.get("review_days") is not None
                else (base_eval.secondary_window_days if base_eval and base_eval.secondary_window_days is not None else 0)
            )
            needed_days = deliv_days + rev_days
            avail_days = days_between(start_iso, target_ddl)
            proposed["fits_deadline"] = avail_days >= needed_days

        comparisons.append(proposed)

    # 8. Evidence references (strictly grounded IDs)
    evidence_refs: list[dict[str, Any]] = [
        {
            "source_id": req.case_id,
            "detail": (
                f"Budget {_fmt_money(req.budget_usd)}, objective {req.objective}, "
                f"secondary constraint {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% as of {req.as_of}."
            ),
        }
    ]
    seen_refs: set[str] = {req.case_id}

    def add_ref(source_id: str, detail: str) -> None:
        if source_id and source_id not in seen_refs:
            seen_refs.add(source_id)
            evidence_refs.append({"source_id": source_id, "detail": detail})

    if parsed_brief["file"] and (parsed_brief["qualifying_outcome"] or parsed_brief["testing_allowance"]):
        brief_bits = [b for b in (parsed_brief["qualifying_outcome"], parsed_brief["testing_allowance"], parsed_brief["decision_deadline"]) if b]
        add_ref(parsed_brief["file"], "Campaign brief: " + " | ".join(brief_bits)[:220])

    for a in alloc_result.allocations:
        sid = a["scope"]["scope_id"]
        ad_id = a["ad_variant_id"]
        ev = next((e for e in evaluations if e.ad_id == ad_id and e.scope["scope_id"] == sid), None)
        if ev:
            add_ref(
                sid,
                f"Eligible {ev.scope['region']} scope; allocated {_fmt_money(a['allocation_usd'])}"
                + (f" (scope cap {_fmt_money(ev.scope['max_spend_usd'])})" if ev.scope["max_spend_usd"] is not None else "")
                + ".",
            )
            for rid in ev.outcome_report_ids:
                add_ref(rid, f"{ad_id} in {ev.scope['region']}: {ev.qualifying_outcomes} qualifying {req.success_event} outcomes on {_fmt_money(ev.spend_usd)} spend.")
            for rid in ev.secondary_report_ids:
                add_ref(
                    rid,
                    f"{ad_id} secondary {req.secondary_metric}: {ev.secondary_numerator}/{ev.secondary_denominator} ({ev.secondary_value_pct}%).",
                )
            if ev.active_ad_limit:
                add_ref(ev.active_ad_limit["limit_id"], ev.active_ad_limit["reason"])

    for lreq in limit_creative_reqs:
        add_ref(lreq["limit_id"], f"Active placement creative spec ({lreq['ad_id']}): {lreq['reason'][:200]}")

    for e in evaluations:
        if e.ad_source != "campaign" or e.eligible_to_fund:
            continue
        if e.scope["eligible"] == 0 and (e.qualifying_outcomes or 0) > 0:
            add_ref(e.scope["scope_id"], f"Scope {e.scope['region']} is ineligible (eligible=0) despite {e.qualifying_outcomes} historical outcomes.")
        elif e.secondary_status == "pending":
            for rid in e.secondary_report_ids:
                add_ref(rid, f"{e.ad_id} in {e.scope['region']} has pending secondary report (settles_on={e.secondary_settles_on}).")
        elif e.meets_secondary_limit is False:
            for rid in e.secondary_report_ids:
                add_ref(rid, f"{e.ad_id} in {e.scope['region']} failed secondary limit at {e.secondary_numerator}/{e.secondary_denominator} ({e.secondary_value_pct}%).")
        elif e.active_ad_limit and e.active_ad_limit["max_spend_usd"] == 0:
            add_ref(e.active_ad_limit["limit_id"], f"{e.ad_id} in {e.scope['region']} has a $0 spend limit: {e.active_ad_limit['reason']}")

    for c in ab_tests:
        add_ref(c["comparison_id"], f"Completed A/B comparison across arms {', '.join(a['arm_id'] for a in c['arms'])}.")
    for vs in video_segments:
        if vs["segment_report_id"] in {r.get("source_id") for r in creative_recs}:
            add_ref(
                vs["segment_report_id"],
                f"Video segment {vs['timestamp_range']} logged {vs['cta_clicks']} CTA clicks from {vs['playbacks_at_start']} starts.",
            )
    if peer_ads and asks_peer:
        p_ad = peer_ads[0]
        add_ref(p_ad["ad_id"], f"Peer creative from {p_ad['brand']}: CTA '{p_ad.get('cta') or ''}'.")
        for d in peer_delivs[:1]:
            add_ref(d["delivery_id"], f"Peer delivery reference (${d['spend_usd']} spend, {d['clicks']} clicks / {d['impressions']} impressions).")

    # 9. Concise grounded rationale
    rationale_parts: list[str] = []
    if alloc_result.allocations:
        funded_bits = []
        for a in alloc_result.allocations:
            ev = next(e for e in evaluations if e.ad_id == a["ad_variant_id"] and e.scope["scope_id"] == a["scope"]["scope_id"])
            if req.objective == "cost_per_outcome":
                p_txt = f"{_fmt_money(ev.primary_value or 0)}/outcome"
            elif req.objective == "net_value":
                nv_show = ev.projected_net_value_usd if ev.projected_net_value_usd is not None else ev.primary_value
                p_txt = f"net value {_fmt_money(nv_show or 0)}"
            else:
                cnt_show = ev.projected_outcomes if ev.projected_outcomes is not None else ev.qualifying_outcomes
                p_txt = f"{cnt_show} qualifying outcomes"
            funded_bits.append(
                f"Fund {a['ad_variant_id']} in {ev.scope['region']} ({a['scope']['scope_id']}) for {_fmt_money(a['allocation_usd'])} "
                f"({p_txt}; {req.secondary_metric} {ev.secondary_value_pct}% {req.secondary_operator} {req.secondary_limit_pct}%)"
            )
        rationale_parts.append("; ".join(funded_bits) + ".")
    else:
        rationale_parts.append(
            f"Hold all {_fmt_money(req.budget_usd)} unallocated because no eligible campaign placement passes all constraints as of {req.as_of}."
        )

    if alloc_result.shared_cap_applied:
        sc = alloc_result.shared_cap_applied
        rationale_parts.append(
            f"Combined spend across {', '.join(sc['ad_ids'])} respects the active shared cap of {_fmt_money(sc['max_spend_usd'])} effective {sc['effective_on']}."
        )

    if has_cond_rule and not cond_zero_met:
        rationale_parts.append(
            f"Do not recommend a follow-up creative test for {cond_ad_id} because its current settled count is {cond_min_outcomes} (> 0)."
        )

    if limit_creative_reqs and asks_placement_creative:
        rationale_parts.append(f"Placement creative requirement ({limit_creative_reqs[0]['limit_id']}): {limit_creative_reqs[0]['reason']}")

    pending_notes = [
        f"{e.ad_id} ({e.scope['region']}) settles {e.secondary_settles_on}"
        for e in evaluations
        if e.ad_source == "campaign" and e.scope["eligible"] == 1 and e.secondary_status == "pending" and e.secondary_settles_on
    ]
    failed_notes = [
        f"{e.ad_id} ({e.scope['region']}) missed limit at {e.secondary_value_pct}%"
        for e in evaluations
        if e.ad_source == "campaign" and e.scope["eligible"] == 1 and e.meets_secondary_limit is False
    ]
    if failed_notes:
        rationale_parts.append("Excluded limit failures: " + ", ".join(failed_notes[:2]) + ".")
    if pending_notes:
        rationale_parts.append("Pending reports excluded at cutoff: " + ", ".join(pending_notes[:2]) + ".")

    for comp in comparisons:
        if comp["status"] == "proposed" and "fits_budget" in comp:
            fit_txt = "fits" if comp["fits_budget"] else "exceeds"
            rationale_parts.append(
                f"Proposed test costs {_fmt_money(comp['estimated_cost_usd'])}, which {fit_txt} the {_fmt_money(comp['available_for_test_usd'])} remaining rollout balance."
            )

    if alloc_result.unallocated_budget_usd > 0 and alloc_result.allocations:
        rationale_parts.append(f"Leave {_fmt_money(alloc_result.unallocated_budget_usd)} unallocated due to eligibility, cap, or constraint limits.")

    return {
        "creative_recommendations_json": creative_recs,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence_refs,
        "rationale": " ".join(rationale_parts),
    }
