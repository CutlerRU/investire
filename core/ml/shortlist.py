from __future__ import annotations

from typing import Any, Dict, Iterable, List

from core.models.domain import CandidateOpportunity


def build_candidate_shortlist(
    candidate_rows: Iterable[Dict[str, Any]],
    long_count: int = 20,
    short_count: int = 20,
) -> Dict[str, List[CandidateOpportunity]]:
    rows = list(candidate_rows)
    long_ranked = sorted(rows, key=lambda row: float(row.get("long_score", 0.0)), reverse=True)[:long_count]
    short_ranked = sorted(rows, key=lambda row: float(row.get("short_score", 0.0)), reverse=True)[:short_count]

    return {
        "long_candidates": [
            _to_candidate(row, side="long", rank=index + 1, score=float(row.get("long_score", 0.0)))
            for index, row in enumerate(long_ranked)
        ],
        "short_candidates": [
            _to_candidate(row, side="short", rank=index + 1, score=float(row.get("short_score", 0.0)))
            for index, row in enumerate(short_ranked)
        ],
    }


def _to_candidate(row: Dict[str, Any], side: str, rank: int, score: float) -> CandidateOpportunity:
    long_score = float(row.get("long_score", 0.0))
    short_score = float(row.get("short_score", 0.0))
    percentile = float(row.get("percentile", score))
    feature_snapshot = row.get("feature_snapshot", {})
    if not isinstance(feature_snapshot, dict):
        feature_snapshot = {}
    return CandidateOpportunity(
        ticker=str(row["ticker"]),
        side=side,
        rank=rank,
        score=score,
        long_score=long_score,
        short_score=short_score,
        percentile=percentile,
        price_snapshot=row.get("price_snapshot", {}) or {},
        feature_snapshot={key: float(value) for key, value in feature_snapshot.items() if isinstance(value, (int, float))},
        annotation_summary=row.get("annotation_summary"),
    )
