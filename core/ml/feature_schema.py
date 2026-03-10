from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class TargetConfig:
    horizon_days: int = 5
    positive_return_threshold: float = 0.0
    top_quantile: float = 0.3
    bottom_quantile: float = 0.3


FEATURE_COLUMNS: List[str] = [
    "close",
    "daily_return_1d",
    "daily_return_5d",
    "daily_return_20d",
    "sma_20_gap_pct",
    "sma_50_gap_pct",
    "sma_200_gap_pct",
    "volatility_20d",
    "atr_14_pct",
    "range_pct",
    "volume_ratio_10d",
    "volume_ratio_20d",
    "breakout_distance_20d",
    "drawdown_from_20d_high_pct",
    "distance_from_20d_low_pct",
    "spy_relative_strength_5d",
    "spy_relative_strength_20d",
    "market_trend_gap_pct",
    "is_above_sma_20",
    "is_above_sma_50",
    "is_above_sma_200",
    "earnings_within_7d",
    "days_since_recent_earnings",
    "llm_news_sentiment",
    "llm_news_corroboration",
    "llm_news_source_quality",
    "official_filing_count_7d",
    "news_volume_7d",
    "llm_news_materiality",
    "llm_news_novelty",
    "llm_news_expectation_gap",
    "llm_news_priced_in",
    "llm_news_bull_case",
    "llm_news_bear_case",
    "llm_news_contradiction",
    "llm_news_squeeze_risk",
    "llm_news_annotation_confidence",
    "llm_news_is_earnings_catalyst",
    "llm_news_is_regulatory_catalyst",
    "llm_news_is_mna_catalyst",
    "llm_news_is_product_catalyst",
    "llm_news_is_macro_catalyst",
    "llm_news_publisher_tier_primary",
]

IDENTIFIER_COLUMNS: List[str] = [
    "date",
    "ticker",
]

TARGET_COLUMNS: List[str] = [
    "future_return_5d",
    "target_up_5d",
    "target_bucket_5d",
    "target_rank_pct_5d",
    "target_is_top_5d",
    "target_is_bottom_5d",
]
