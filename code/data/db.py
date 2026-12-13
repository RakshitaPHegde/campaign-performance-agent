"""Read-only SQLite and campaign-brief retrieval with strict as_of temporal filtering."""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import BRIEFS_DIR, SQLITE_FILES


@dataclass(frozen=True)
class MarketingRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


def _opt_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    return float(s) if s != "" else None


def load_requests(csv_path: Path) -> list[MarketingRequest]:
    """Load marketing request rows from a CSV file."""
    rows: list[MarketingRequest] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(
                MarketingRequest(
                    case_id=raw["case_id"].strip(),
                    campaign_id=raw["campaign_id"].strip(),
                    question=raw["question"].strip(),
                    as_of=raw["as_of"].strip(),
                    decision_deadline=raw["decision_deadline"].strip(),
                    budget_usd=float(raw["budget_usd"]),
                    objective=raw["objective"].strip(),
                    success_event=raw["success_event"].strip(),
                    outcome_value_usd=_opt_float(raw.get("outcome_value_usd")),
                    incentive_cost_usd=_opt_float(raw.get("incentive_cost_usd")),
                    secondary_metric=raw["secondary_metric"].strip(),
                    secondary_operator=raw["secondary_operator"].strip(),
                    secondary_limit_pct=float(raw["secondary_limit_pct"]),
                )
            )
    return rows


def parse_campaign_brief(brief: dict[str, str]) -> dict[str, str]:
    """Extract structured summary fields from a campaign brief markdown record."""
    text = brief.get("content") or ""
    parsed: dict[str, str] = {
        "campaign_id": brief.get("campaign_id", ""),
        "file": brief.get("file", ""),
        "title": "",
        "about": "",
        "primary_metric": "",
        "qualifying_outcome": "",
        "total_budget": "",
        "testing_allowance": "",
        "decision_deadline": "",
    }
    if not text:
        return parsed

    m_title = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    if m_title:
        parsed["title"] = m_title.group(1).strip()

    m_about = re.search(
        r"##\s+What the campaign is about\s*\n+(.*?)(?:\n##\s+|\Z)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if m_about:
        parsed["about"] = " ".join(line.strip() for line in m_about.group(1).splitlines() if line.strip())

    field_patterns = {
        "primary_metric": r"-\s+\*\*Primary metric\*\*\s+(.+)",
        "qualifying_outcome": r"-\s+\*\*Qualifying outcome\*\*\s+(.+)",
        "total_budget": r"-\s+\*\*Total budget\*\*\s+(.+)",
        "testing_allowance": r"-\s+\*\*Testing allowance\*\*\s+(.+)",
        "decision_deadline": r"-\s+\*\*Decision deadline\*\*\s+(.+)",
    }
    for key, pat in field_patterns.items():
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            parsed[key] = m.group(1).strip()

    return parsed


def load_campaign_briefs(briefs_dir: Path = BRIEFS_DIR) -> dict[str, dict[str, str]]:
    """Parse all campaign brief markdown files indexed by campaign_id."""
    briefs: dict[str, dict[str, str]] = {}
    for md_path in sorted(briefs_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        m = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", text)
        if m:
            cid = m.group(1).strip()
            briefs[cid] = {
                "campaign_id": cid,
                "file": str(md_path.relative_to(briefs_dir.parent.parent)).replace("\\", "/"),
                "content": text,
            }
    return briefs


class DatasetRepository:
    """Read-only SQLite gateway enforcing strict as_of visibility cutoffs."""

    def __init__(self, sqlite_files: dict[str, Path] | None = None, briefs_dir: Path = BRIEFS_DIR) -> None:
        self.sqlite_files = sqlite_files or SQLITE_FILES
        self.briefs = load_campaign_briefs(briefs_dir)
        self._conns: dict[str, sqlite3.Connection] = {}

    def _conn(self, key: str) -> sqlite3.Connection:
        conn = self._conns.get(key)
        if conn is None:
            path = self.sqlite_files[key]
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._conns[key] = conn
        return conn

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def get_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        return self.briefs.get(campaign_id, {"campaign_id": campaign_id, "file": "", "content": ""})

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        rows = self._conn("case_scopes").execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        rows = self._conn("ads").execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_deliveries_for_scopes(
        self, scope_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        qmarks = ",".join("?" * len(scope_ids))
        rows = self._conn("delivery_report").execute(
            f"""
            SELECT * FROM delivery_report
            WHERE scope_id IN ({qmarks}) AND delivery_date <= ?
            ORDER BY delivery_id
            """,
            (*scope_ids, as_of),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_peer_deliveries_for_ads(self, ad_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Retrieve deliveries (with peer scopes) for peer ads visible by as_of."""
        if not ad_ids:
            return []
        qmarks = ",".join("?" * len(ad_ids))
        d_rows = self._conn("delivery_report").execute(
            f"""
            SELECT * FROM delivery_report
            WHERE ad_id IN ({qmarks}) AND delivery_date <= ?
            ORDER BY delivery_id
            """,
            (*ad_ids, as_of),
        ).fetchall()
        deliveries = [dict(r) for r in d_rows]
        if not deliveries:
            return []
        sids = sorted({d["scope_id"] for d in deliveries})
        sq = ",".join("?" * len(sids))
        s_rows = self._conn("case_scopes").execute(
            f"SELECT * FROM case_scopes WHERE scope_id IN ({sq}) AND case_id IS NULL",
            tuple(sids),
        ).fetchall()
        peer_scopes = {r["scope_id"]: dict(r) for r in s_rows}
        out: list[dict[str, Any]] = []
        for d in deliveries:
            if d["scope_id"] in peer_scopes:
                item = dict(d)
                item["scope"] = peer_scopes[d["scope_id"]]
                out.append(item)
        return out

    def get_outcome_reports(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Return latest outcome/funnel report per (delivery_id, event) with reported_on <= as_of."""
        if not delivery_ids:
            return []
        qmarks = ",".join("?" * len(delivery_ids))
        rows = self._conn("outcome_reports").execute(
            f"""
            SELECT * FROM outcome_reports
            WHERE delivery_id IN ({qmarks}) AND reported_on <= ?
            ORDER BY delivery_id, event, reported_on DESC, report_id DESC
            """,
            (*delivery_ids, as_of),
        ).fetchall()
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            key = (r["delivery_id"], r["event"])
            if key not in latest:
                latest[key] = dict(r)
        return list(latest.values())

    def get_secondary_reports(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Return latest secondary report per (delivery_id, metric) with reported_on <= as_of."""
        if not delivery_ids:
            return []
        qmarks = ",".join("?" * len(delivery_ids))
        rows = self._conn("secondary_reports").execute(
            f"""
            SELECT * FROM secondary_reports
            WHERE delivery_id IN ({qmarks}) AND reported_on <= ?
            ORDER BY delivery_id, metric, reported_on DESC, report_id DESC
            """,
            (*delivery_ids, as_of),
        ).fetchall()
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            key = (r["delivery_id"], r["metric"])
            if key not in latest:
                latest[key] = dict(r)
        return list(latest.values())

    def get_active_ad_limits(
        self, scope_ids: list[str], as_of: str
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Return active ad_limit per (scope_id, ad_id) with effective_on <= as_of and reported_on <= as_of."""
        if not scope_ids:
            return {}
        qmarks = ",".join("?" * len(scope_ids))
        rows = self._conn("ad_limits").execute(
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({qmarks})
              AND effective_on <= ?
              AND reported_on <= ?
            ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC, limit_id DESC
            """,
            (*scope_ids, as_of, as_of),
        ).fetchall()
        active: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            key = (r["scope_id"], r["ad_id"])
            if key not in active:
                active[key] = dict(r)
        return active

    def get_ab_tests_for_deliveries(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Retrieve all arms/deliveries of completed A/B comparisons touching delivery_ids by as_of."""
        if not delivery_ids:
            return []
        qmarks = ",".join("?" * len(delivery_ids))
        comp_rows = self._conn("ab_tests").execute(
            f"""
            SELECT DISTINCT comparison_id FROM ab_tests
            WHERE delivery_id IN ({qmarks}) AND reported_on <= ?
            ORDER BY comparison_id
            """,
            (*delivery_ids, as_of),
        ).fetchall()
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        cq = ",".join("?" * len(comp_ids))
        rows = self._conn("ab_tests").execute(
            f"""
            SELECT * FROM ab_tests
            WHERE comparison_id IN ({cq}) AND reported_on <= ?
            ORDER BY comparison_id, arm_id, delivery_id
            """,
            (*comp_ids, as_of),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_video_segments(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        qmarks = ",".join("?" * len(delivery_ids))
        rows = self._conn("video_segment_metrics").execute(
            f"""
            SELECT * FROM video_segment_metrics
            WHERE delivery_id IN ({qmarks}) AND reported_on <= ?
            ORDER BY delivery_id, segment_start_ms, segment_end_ms
            """,
            (*delivery_ids, as_of),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_deliveries_by_ids(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        qmarks = ",".join("?" * len(delivery_ids))
        rows = self._conn("delivery_report").execute(
            f"""
            SELECT * FROM delivery_report
            WHERE delivery_id IN ({qmarks}) AND delivery_date <= ?
            ORDER BY delivery_id
            """,
            (*delivery_ids, as_of),
        ).fetchall()
        return [dict(r) for r in rows]
