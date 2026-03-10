from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from core.models.domain import NewsEventAnnotation
from ports.llm_port import LLMPort


class NewsFeatureCache:
    REQUIRED_KEYS = {
        "sentiment_score",
        "corroboration_score",
        "source_quality_score",
        "official_filing_count_7d",
        "news_volume_7d",
        "dominant_catalyst",
        "contradiction_score",
        "materiality_score",
        "novelty_score",
        "expectation_gap_score",
        "priced_in_score",
        "bull_case_strength",
        "bear_case_strength",
        "squeeze_risk_score",
        "annotation_confidence",
        "publisher_tier",
        "summary",
    }

    def __init__(
        self,
        base_path: str = "storage/ml_news_cache",
        llm_port: LLMPort | None = None,
    ):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.llm_port = llm_port

    def load(self, ticker: str, as_of_date: str) -> Dict[str, Any] | None:
        path = self._path_for(ticker, as_of_date)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, ticker: str, as_of_date: str, payload: Dict[str, Any]) -> None:
        path = self._path_for(ticker, as_of_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_or_compute(
        self,
        ticker: str,
        as_of_date: str,
        news_items: Iterable[Dict[str, Any]],
    ) -> Dict[str, Any]:
        cached = self.load(ticker, as_of_date)
        if cached is not None and self.REQUIRED_KEYS.issubset(cached.keys()):
            return cached

        payload = self._compute_annotation_payload(ticker, as_of_date, list(news_items))
        self.save(ticker, as_of_date, payload)
        return payload

    def project_features(self, summary: Dict[str, Any]) -> Dict[str, float]:
        dominant_catalyst = summary.get("dominant_catalyst", "none")
        publisher_tier = summary.get("publisher_tier", "secondary")
        return {
            "llm_news_sentiment": float(summary.get("sentiment_score", 0.0)),
            "llm_news_corroboration": float(summary.get("corroboration_score", 0.0)),
            "llm_news_source_quality": float(summary.get("source_quality_score", 0.0)),
            "official_filing_count_7d": float(summary.get("official_filing_count_7d", 0.0)),
            "news_volume_7d": float(summary.get("news_volume_7d", 0.0)),
            "llm_news_materiality": float(summary.get("materiality_score", 0.0)),
            "llm_news_novelty": float(summary.get("novelty_score", 0.0)),
            "llm_news_expectation_gap": float(summary.get("expectation_gap_score", 0.0)),
            "llm_news_priced_in": float(summary.get("priced_in_score", 0.0)),
            "llm_news_bull_case": float(summary.get("bull_case_strength", 0.0)),
            "llm_news_bear_case": float(summary.get("bear_case_strength", 0.0)),
            "llm_news_contradiction": float(summary.get("contradiction_score", 0.0)),
            "llm_news_squeeze_risk": float(summary.get("squeeze_risk_score", 0.0)),
            "llm_news_annotation_confidence": float(summary.get("annotation_confidence", 0.0)),
            "llm_news_is_earnings_catalyst": float(dominant_catalyst == "earnings"),
            "llm_news_is_regulatory_catalyst": float(dominant_catalyst == "regulatory"),
            "llm_news_is_mna_catalyst": float(dominant_catalyst == "mna"),
            "llm_news_is_product_catalyst": float(dominant_catalyst == "product"),
            "llm_news_is_macro_catalyst": float(dominant_catalyst == "macro"),
            "llm_news_publisher_tier_primary": float(publisher_tier == "primary"),
        }

    def _compute_annotation_payload(
        self,
        ticker: str,
        as_of_date: str,
        news_items: list[Dict[str, Any]],
    ) -> Dict[str, Any]:
        heuristic = _heuristic_annotation(ticker, as_of_date, news_items)
        if not self.llm_port or not news_items:
            return heuristic.model_dump()

        try:
            annotation = self._annotate_with_llm(ticker, as_of_date, news_items, heuristic)
            return annotation.model_dump()
        except Exception as exc:
            print(f"[news-cache] LLM annotation failed for {ticker} {as_of_date}: {exc}")
            return heuristic.model_dump()

    def _annotate_with_llm(
        self,
        ticker: str,
        as_of_date: str,
        news_items: list[Dict[str, Any]],
        heuristic: NewsEventAnnotation,
    ) -> NewsEventAnnotation:
        compact_items = []
        for item in news_items[:15]:
            compact_items.append(
                {
                    "headline": item.get("headline", ""),
                    "summary": item.get("summary", ""),
                    "source": item.get("source", ""),
                    "time": item.get("time", ""),
                    "corroboration_count": item.get("corroboration_count", 1),
                    "corroborating_sources": item.get("corroborating_sources", []),
                    "api_sources": item.get("api_sources", []),
                }
            )

        system_prompt = """You annotate stock-market news bundles for an ML feature store.
Return only a strict JSON object matching the schema.

Scoring guidance:
- sentiment_score: -1 bearish to +1 bullish
- materiality_score: 0 low importance to 1 highly market-moving
- novelty_score: 0 known/old to 1 genuinely new information
- expectation_gap_score: -1 negative surprise vs expectations, +1 positive surprise vs expectations
- priced_in_score: 0 not priced in, 1 fully priced in
- bull_case_strength / bear_case_strength: independent conviction scores from 0 to 1
- contradiction_score: 0 aligned evidence, 1 highly conflicting evidence
- squeeze_risk_score: 0 no squeeze risk, 1 extreme squeeze/headline trap risk
- annotation_confidence: confidence in your classification

Catalyst choices must be one of: earnings, regulatory, mna, product, macro, none, other.
Publisher tier:
- primary: SEC filings, Reuters, Bloomberg, AP, Dow Jones, company press release
- mixed: combination of primary and secondary
- secondary: lower-tier or mostly commentary sources
"""

        user_prompt = json.dumps(
            {
                "ticker": ticker,
                "as_of_date": as_of_date,
                "heuristic_baseline": heuristic.model_dump(),
                "news_bundle": compact_items,
            },
            indent=2,
        )
        annotation = self.llm_port.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=NewsEventAnnotation,
        )
        annotation.ticker = ticker
        annotation.as_of_date = as_of_date
        annotation.raw_items = len(news_items)
        return annotation

    def _path_for(self, ticker: str, as_of_date: str) -> Path:
        safe_ticker = ticker.replace("/", "_").upper()
        return self.base_path / safe_ticker / f"{as_of_date}.json"


def _heuristic_annotation(ticker: str, as_of_date: str, news_items: list[Dict[str, Any]]) -> NewsEventAnnotation:
    positive_terms = {"beat", "surge", "growth", "upgrade", "profit", "record", "expands", "wins", "raises"}
    negative_terms = {"miss", "drop", "lawsuit", "cuts", "downgrade", "fraud", "decline", "investigation", "warns"}
    high_authority_sources = {"reuters", "associated press", "sec", "bloomberg", "financial times", "dow jones"}
    squeeze_terms = {"short squeeze", "meme", "reddit", "gamma", "speculation"}
    catalyst_keywords = {
        "earnings": {"earnings", "guidance", "revenue", "eps"},
        "regulatory": {"sec", "investigation", "lawsuit", "regulator", "antitrust"},
        "mna": {"acquire", "merger", "deal", "buyout", "stake"},
        "product": {"launch", "product", "approval", "release", "contract"},
        "macro": {"rates", "fed", "tariff", "inflation", "jobs", "macro"},
    }

    sentiment_score = 0.0
    corroboration_score = 0.0
    source_quality = 0.0
    official_filing_count = 0
    squeeze_risk = 0.0
    catalyst_counts = {key: 0 for key in catalyst_keywords}

    for item in news_items:
        text = f"{item.get('headline', '')} {item.get('summary', '')}".lower()
        positive_hits = sum(term in text for term in positive_terms)
        negative_hits = sum(term in text for term in negative_terms)
        sentiment_score += positive_hits
        sentiment_score -= negative_hits
        corroboration_score += float(item.get("corroboration_count", 1))

        source = item.get("source", "").lower()
        api_sources = item.get("api_sources", [])
        if not isinstance(api_sources, list):
            api_sources = [item.get("api_source", "")]
        combined_source = f"{source} {' '.join(api_sources)}".lower()
        if any(authority in combined_source for authority in high_authority_sources):
            source_quality += 1.0
        if "sec" in combined_source:
            official_filing_count += 1
        if any(term in text for term in squeeze_terms):
            squeeze_risk += 1.0

        for catalyst, keywords in catalyst_keywords.items():
            if any(keyword in text for keyword in keywords):
                catalyst_counts[catalyst] += 1

    count = max(len(news_items), 1)
    normalized_sentiment = max(min(sentiment_score / count / 2.0, 1.0), -1.0)
    dominant_catalyst = max(catalyst_counts, key=catalyst_counts.get) if news_items else "none"
    contradiction_score = 1.0 if sentiment_score != 0 and abs(sentiment_score) < len(news_items) else 0.0
    materiality_score = min((sum(catalyst_counts.values()) + official_filing_count) / max(count, 1), 1.0)
    novelty_score = 0.2 + min(float(len({item.get('headline', '') for item in news_items})) / max(count, 1), 1.0) * 0.6
    expectation_gap_score = normalized_sentiment * (0.5 + (materiality_score / 2.0))
    priced_in_score = min(corroboration_score / max(count * 3.0, 1.0), 1.0)
    bull_case_strength = max(normalized_sentiment, 0.0) * (1.0 - contradiction_score / 2.0)
    bear_case_strength = max(-normalized_sentiment, 0.0) * (1.0 - contradiction_score / 2.0)
    publisher_tier = "primary" if source_quality >= count * 0.6 else "mixed" if source_quality > 0 else "secondary"
    summary = (
        "No material news in window."
        if not news_items
        else f"{dominant_catalyst.title()}-led bundle with sentiment {normalized_sentiment:.2f} from {count} items."
    )

    return NewsEventAnnotation(
        ticker=ticker,
        as_of_date=as_of_date,
        sentiment_score=normalized_sentiment,
        corroboration_score=corroboration_score / count,
        source_quality_score=source_quality / count,
        official_filing_count_7d=float(official_filing_count),
        news_volume_7d=float(len(news_items)),
        dominant_catalyst=dominant_catalyst if news_items else "none",
        contradiction_score=contradiction_score,
        materiality_score=materiality_score,
        novelty_score=min(max(novelty_score, 0.0), 1.0),
        expectation_gap_score=max(min(expectation_gap_score, 1.0), -1.0),
        priced_in_score=max(min(priced_in_score, 1.0), 0.0),
        bull_case_strength=min(max(bull_case_strength, 0.0), 1.0),
        bear_case_strength=min(max(bear_case_strength, 0.0), 1.0),
        squeeze_risk_score=min(squeeze_risk / count, 1.0),
        annotation_confidence=0.45 if news_items else 0.0,
        raw_items=len(news_items),
        publisher_tier=publisher_tier,
        summary=summary,
    )
