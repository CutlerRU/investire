from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from adapters.market_data.aggregated_news_adapter import MultiSourceNewsAdapter
from adapters.market_data.fmp_adapter import FMPAdapter
from adapters.market_data.yfinance_adapter import YahooFinanceAdapter
from core.ml.feature_schema import FEATURE_COLUMNS, IDENTIFIER_COLUMNS, TARGET_COLUMNS, TargetConfig
from core.ml.news_feature_cache import NewsFeatureCache
from ports.llm_port import LLMPort


DEFAULT_UNIVERSE = [
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD",
    "AVGO", "NFLX", "CRM", "JPM", "BAC", "XOM", "CVX", "UNH", "LLY", "COST",
]


@dataclass
class DatasetBuildConfig:
    start_date: str
    end_date: str
    benchmark_ticker: str = "SPY"
    target: TargetConfig = TargetConfig()
    include_event_features: bool = True
    progress_interval: int = 25


class MarketDatasetBuilder:
    def __init__(
        self,
        market_data: Optional[YahooFinanceAdapter] = None,
        news_data: Optional[MultiSourceNewsAdapter] = None,
        earnings_data: Optional[FMPAdapter] = None,
        news_cache: Optional[NewsFeatureCache] = None,
        annotation_llm: Optional[LLMPort] = None,
    ):
        self.market_data = market_data or YahooFinanceAdapter()
        self.news_data = news_data or MultiSourceNewsAdapter()
        self.earnings_data = earnings_data or FMPAdapter()
        self.news_cache = news_cache or NewsFeatureCache(llm_port=annotation_llm or _default_annotation_llm())

    def build_dataset(
        self,
        tickers: Iterable[str],
        config: DatasetBuildConfig,
        output_path: Optional[str] = None,
    ) -> pd.DataFrame:
        benchmark_frame = self._prepare_benchmark_frame(config.benchmark_ticker, config)
        frames = []
        earnings_schedule = self._load_earnings_schedule(tickers, config)
        ticker_list = [ticker for ticker in sorted(set(tickers)) if ticker != config.benchmark_ticker]
        total_tickers = len(ticker_list)

        for index, ticker in enumerate(ticker_list, start=1):
            print(f"[dataset] [{index}/{total_tickers}] Fetching {ticker}...")

            bars = self.market_data.get_historical_bars(ticker, config.start_date, config.end_date)
            if bars is None or bars.empty:
                print(f"[dataset] [{index}/{total_tickers}] Skipped {ticker}: no bars returned")
                continue

            feature_frame = self._build_feature_frame(
                ticker,
                bars,
                benchmark_frame,
                config,
                earnings_schedule.get(ticker, []),
            )
            if not feature_frame.empty:
                frames.append(feature_frame)
                print(f"[dataset] [{index}/{total_tickers}] Added {ticker}: {len(feature_frame)} rows")
            else:
                print(f"[dataset] [{index}/{total_tickers}] Skipped {ticker}: no usable rows")

        if not frames:
            dataset = pd.DataFrame(columns=IDENTIFIER_COLUMNS + FEATURE_COLUMNS + TARGET_COLUMNS)
        else:
            dataset = (
                pd.concat(frames, ignore_index=True)
                .sort_values(["date", "ticker"])
                .reset_index(drop=True)
            )
            dataset = self._assign_cross_sectional_targets(dataset, config.target)

        if output_path:
            self._write_dataset(dataset, output_path)

        return dataset

    def _prepare_benchmark_frame(self, ticker: str, config: DatasetBuildConfig) -> pd.DataFrame:
        bars = self.market_data.get_historical_bars(ticker, config.start_date, config.end_date)
        if bars is None or bars.empty:
            raise ValueError(f"No benchmark data found for {ticker}")

        frame = self._normalize_bars(bars)
        frame["benchmark_return_5d"] = frame["close"].pct_change(5)
        frame["benchmark_return_20d"] = frame["close"].pct_change(20)
        frame["benchmark_sma_50"] = frame["close"].rolling(50).mean()
        frame["market_trend_gap_pct"] = ((frame["close"] / frame["benchmark_sma_50"]) - 1.0) * 100.0
        return frame[["date", "benchmark_return_5d", "benchmark_return_20d", "market_trend_gap_pct"]]

    def _build_feature_frame(
        self,
        ticker: str,
        bars: pd.DataFrame,
        benchmark_frame: pd.DataFrame,
        config: DatasetBuildConfig,
        earnings_dates: list[str],
    ) -> pd.DataFrame:
        frame = self._normalize_bars(bars)
        close = frame["close"]
        high = frame["high"]
        low = frame["low"]
        volume = frame["volume"]

        frame["daily_return_1d"] = close.pct_change(1)
        frame["daily_return_5d"] = close.pct_change(5)
        frame["daily_return_20d"] = close.pct_change(20)

        sma_20 = close.rolling(20).mean()
        sma_50 = close.rolling(50).mean()
        sma_200 = close.rolling(200).mean()
        frame["sma_20_gap_pct"] = ((close / sma_20) - 1.0) * 100.0
        frame["sma_50_gap_pct"] = ((close / sma_50) - 1.0) * 100.0
        frame["sma_200_gap_pct"] = ((close / sma_200) - 1.0) * 100.0

        true_range = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        frame["volatility_20d"] = close.pct_change().rolling(20).std() * (252 ** 0.5)
        frame["atr_14_pct"] = (true_range.rolling(14).mean() / close) * 100.0
        frame["range_pct"] = ((high - low) / close) * 100.0
        frame["volume_ratio_10d"] = volume / volume.rolling(10).mean()
        frame["volume_ratio_20d"] = volume / volume.rolling(20).mean()

        rolling_high_20 = high.rolling(20).max()
        rolling_low_20 = low.rolling(20).min()
        frame["breakout_distance_20d"] = ((close / rolling_high_20) - 1.0) * 100.0
        frame["drawdown_from_20d_high_pct"] = ((close / rolling_high_20) - 1.0) * 100.0
        frame["distance_from_20d_low_pct"] = ((close / rolling_low_20) - 1.0) * 100.0

        frame["is_above_sma_20"] = (close > sma_20).astype(int)
        frame["is_above_sma_50"] = (close > sma_50).astype(int)
        frame["is_above_sma_200"] = (close > sma_200).astype(int)

        frame = frame.merge(benchmark_frame, on="date", how="left")
        frame["spy_relative_strength_5d"] = frame["daily_return_5d"] - frame["benchmark_return_5d"]
        frame["spy_relative_strength_20d"] = frame["daily_return_20d"] - frame["benchmark_return_20d"]

        event_features = self._build_event_feature_frame(
            ticker=ticker,
            dates=frame["date"],
            earnings_dates=earnings_dates,
            include_event_features=config.include_event_features,
            progress_interval=config.progress_interval,
        )
        frame = frame.merge(event_features, on="date", how="left")

        frame["future_return_5d"] = close.shift(-config.target.horizon_days) / close - 1.0
        frame["ticker"] = ticker

        dataset = frame[IDENTIFIER_COLUMNS + FEATURE_COLUMNS + ["future_return_5d"]].dropna().copy()
        dataset["date"] = pd.to_datetime(dataset["date"]).dt.strftime("%Y-%m-%d")
        return dataset

    def _normalize_bars(self, bars: pd.DataFrame) -> pd.DataFrame:
        frame = bars.reset_index().rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        if "date" not in frame.columns:
            frame = frame.rename(columns={frame.columns[0]: "date"})
        frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None)
        return frame[["date", "open", "high", "low", "close", "volume"]].copy()

    def _write_dataset(self, dataset: pd.DataFrame, output_path: str) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".parquet":
            dataset.to_parquet(path, index=False)
        else:
            dataset.to_csv(path, index=False)

    def _load_earnings_schedule(self, tickers: Iterable[str], config: DatasetBuildConfig) -> dict[str, list[str]]:
        earnings_by_ticker: dict[str, list[str]] = {}
        if self.earnings_data.api_key:
            try:
                events = self.earnings_data.get_earnings_calendar(config.start_date, config.end_date)
                for event in events:
                    symbol = event.get("symbol")
                    date_str = event.get("date")
                    if symbol and date_str:
                        earnings_by_ticker.setdefault(symbol, []).append(date_str)
            except Exception:
                pass

        if earnings_by_ticker:
            return earnings_by_ticker

        for ticker in tickers:
            earnings_by_ticker[ticker] = []
        return earnings_by_ticker

    def _build_event_feature_frame(
        self,
        ticker: str,
        dates: pd.Series,
        earnings_dates: list[str],
        include_event_features: bool,
        progress_interval: int,
    ) -> pd.DataFrame:
        records = []
        normalized_earnings = sorted(pd.to_datetime(earnings_dates)) if earnings_dates else []
        total_dates = len(dates)

        for index, current_date in enumerate(pd.to_datetime(dates), start=1):
            date_str = current_date.strftime("%Y-%m-%d")
            if include_event_features:
                news_items = self.news_data.get_aggregated_news(ticker, target_date=date_str, limit_per_source=10)
                cached_summary = self.news_cache.get_or_compute(ticker, date_str, news_items)
            else:
                news_items = []
                cached_summary = {}

            if include_event_features and (index == 1 or index % progress_interval == 0 or index == total_dates):
                pct = (index / total_dates) * 100.0
                print(f"[dataset] {ticker} event features {index}/{total_dates} ({pct:.1f}%)")

            earnings_within_7d = 0
            days_since_recent_earnings = -1

            if normalized_earnings:
                future_gaps = [(earnings_date - current_date).days for earnings_date in normalized_earnings]
                positive_gaps = [gap for gap in future_gaps if 0 <= gap <= 7]
                earnings_within_7d = 1 if positive_gaps else 0

                past_gaps = [(current_date - earnings_date).days for earnings_date in normalized_earnings]
                non_negative_past = [gap for gap in past_gaps if gap >= 0]
                if non_negative_past:
                    days_since_recent_earnings = min(non_negative_past)

            records.append(
                {
                    "date": current_date,
                    "earnings_within_7d": earnings_within_7d,
                    "days_since_recent_earnings": days_since_recent_earnings,
                    **self.news_cache.project_features(cached_summary),
                }
            )

        return pd.DataFrame.from_records(records)

    def _assign_cross_sectional_targets(self, dataset: pd.DataFrame, target: TargetConfig) -> pd.DataFrame:
        dataset = dataset.copy()
        dataset["target_up_5d"] = (dataset["future_return_5d"] > target.positive_return_threshold).astype(int)
        dataset["target_rank_pct_5d"] = dataset.groupby("date")["future_return_5d"].rank(pct=True, method="first")
        dataset["target_bucket_5d"] = 1
        dataset.loc[dataset["target_rank_pct_5d"] >= (1.0 - target.top_quantile), "target_bucket_5d"] = 2
        dataset.loc[dataset["target_rank_pct_5d"] <= target.bottom_quantile, "target_bucket_5d"] = 0
        dataset["target_is_top_5d"] = (dataset["target_bucket_5d"] == 2).astype(int)
        dataset["target_is_bottom_5d"] = (dataset["target_bucket_5d"] == 0).astype(int)
        return dataset[IDENTIFIER_COLUMNS + FEATURE_COLUMNS + TARGET_COLUMNS]


def _default_annotation_llm() -> Optional[LLMPort]:
    try:
        from adapters.llm.litellm_adapter import LiteLLMAdapter

        return LiteLLMAdapter(model_name="vertex_ai/gemini-3.1-flash-lite-preview")
    except Exception:
        return None
