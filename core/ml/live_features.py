from __future__ import annotations

from typing import Any, Dict, Iterable

import pandas as pd

from core.ml.news_feature_cache import NewsFeatureCache
from ports.llm_port import LLMPort


def build_live_feature_row(
    ticker: str,
    as_of_date: str,
    price_data: Dict[str, Any],
    market_context: Dict[str, Any],
    news_items: Iterable[Dict[str, Any]],
    earnings_tickers: set[str] | None = None,
    news_cache: NewsFeatureCache | None = None,
    annotation_llm: LLMPort | None = None,
) -> pd.DataFrame:
    earnings_tickers = earnings_tickers or set()
    news_cache = news_cache or NewsFeatureCache(llm_port=annotation_llm or _default_annotation_llm())
    current_price = float(price_data.get("current_price", 0.0) or 0.0)
    sma_20 = _coerce_numeric(price_data.get("sma_20"))
    sma_50 = _coerce_numeric(price_data.get("sma_50"))
    sma_200 = _coerce_numeric(price_data.get("sma_200"))
    support_6mo = _coerce_numeric(price_data.get("support_6mo"))
    resistance_6mo = _coerce_numeric(price_data.get("resistance_6mo"))
    momentum_1w = _coerce_numeric(price_data.get("momentum_1_week_pct")) / 100.0
    rel_volume = _parse_percent(price_data.get("volume_relative_10d")) / 100.0
    market_gap = _compute_gap(
        _coerce_numeric(market_context.get("current_price")),
        _coerce_numeric(market_context.get("sma_50")),
    )
    news_items = list(news_items)
    cached_summary = news_cache.get_or_compute(ticker, as_of_date, news_items)

    row = {
        "date": as_of_date,
        "ticker": ticker,
        "close": current_price,
        "daily_return_1d": momentum_1w / 5.0,
        "daily_return_5d": momentum_1w,
        "daily_return_20d": momentum_1w * 4.0,
        "sma_20_gap_pct": _compute_gap(current_price, sma_20),
        "sma_50_gap_pct": _compute_gap(current_price, sma_50),
        "sma_200_gap_pct": _compute_gap(current_price, sma_200),
        "volatility_20d": abs(momentum_1w) * 3.0,
        "atr_14_pct": abs(_compute_gap(current_price, support_6mo)) / 14.0 if support_6mo else 0.0,
        "range_pct": abs(_compute_gap(resistance_6mo, support_6mo)),
        "volume_ratio_10d": rel_volume if rel_volume > 0 else 1.0,
        "volume_ratio_20d": rel_volume if rel_volume > 0 else 1.0,
        "breakout_distance_20d": _compute_gap(current_price, resistance_6mo),
        "drawdown_from_20d_high_pct": _compute_gap(current_price, resistance_6mo),
        "distance_from_20d_low_pct": _compute_gap(current_price, support_6mo),
        "spy_relative_strength_5d": momentum_1w - (_coerce_numeric(market_context.get("momentum_1_week_pct")) / 100.0),
        "spy_relative_strength_20d": (momentum_1w * 4.0) - ((_coerce_numeric(market_context.get("momentum_1_week_pct")) / 100.0) * 4.0),
        "market_trend_gap_pct": market_gap,
        "is_above_sma_20": int(bool(sma_20 and current_price > sma_20)),
        "is_above_sma_50": int(bool(sma_50 and current_price > sma_50)),
        "is_above_sma_200": int(bool(sma_200 and current_price > sma_200)),
        "earnings_within_7d": int(ticker in earnings_tickers),
        "days_since_recent_earnings": -1,
        **news_cache.project_features(cached_summary),
    }

    return pd.DataFrame([row])


def _coerce_numeric(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace("%", ""))
        except ValueError:
            return 0.0
    return 0.0


def _parse_percent(value: Any) -> float:
    return _coerce_numeric(value)


def _compute_gap(numerator: float, denominator: float) -> float:
    if not denominator:
        return 0.0
    return ((numerator / denominator) - 1.0) * 100.0


def _default_annotation_llm() -> LLMPort | None:
    try:
        from adapters.llm.litellm_adapter import LiteLLMAdapter

        return LiteLLMAdapter(model_name="vertex_ai/gemini-3.1-flash-lite-preview")
    except Exception:
        return None
