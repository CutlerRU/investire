import yfinance as yf
import json
import time
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime, timedelta
from yfinance.exceptions import YFRateLimitError

from ports.market_data_port import MarketDataPort

class YahooFinanceAdapter(MarketDataPort):
    def __init__(self):
        self.cache_file = Path("storage/earnings_cache.json")
        self.earnings_cache = {}
        self.earnings_cache_generated_at = None
        self._warned_unsafe_earnings_cache = False
        self._sec_filings_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._history_cache: Dict[tuple[str, str, str, str], Any] = {}
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r") as f:
                    cached_data = json.load(f)
                    if isinstance(cached_data, dict) and "earnings" in cached_data:
                        self.earnings_cache = cached_data.get("earnings", {})
                        self.earnings_cache_generated_at = cached_data.get("_meta", {}).get("generated_at")
                    elif isinstance(cached_data, dict):
                        self.earnings_cache = cached_data
            except Exception as e:
                print(f"Error loading earnings cache: {e}")

    def get_current_price(self, ticker: str, target_date: str = None) -> float:
        """Returns the price at the target_date or current live price."""
        ticker_obj = yf.Ticker(ticker)
        if not target_date:
            fast_info = ticker_obj.fast_info
            if fast_info and 'lastPrice' in fast_info:
                 return float(fast_info['lastPrice'])
            hist = self._retry_yf_request(lambda: ticker_obj.history(period="1d"), f"{ticker} current price")
            return float(hist['Close'].iloc[-1]) if not hist.empty else 0.0
        
        # Historical: Get data up to the target date
        hist = self._retry_yf_request(
            lambda: ticker_obj.history(start="2024-01-01", end=target_date),
            f"{ticker} historical price",
        )
        return float(hist['Close'].iloc[-1]) if not hist.empty else 0.0

    def get_price_range(self, ticker: str, start_date: str, end_date: str) -> Dict[str, float]:
        """Returns period high/low/close for stop-loss simulation."""
        hist = self.get_historical_bars(ticker, start_date, end_date)
        if hist.empty:
            return {"high": 0.0, "low": 0.0, "close": 0.0}

        return {
            "high": float(hist["High"].max()),
            "low": float(hist["Low"].min()),
            "close": float(hist["Close"].iloc[-1])
        }

    def get_historical_bars(self, ticker: str, start_date: str, end_date: str, interval: str = "1d"):
        """Returns historical OHLCV bars inclusive of the end date."""
        cache_key = (ticker, start_date, end_date, interval)
        if cache_key in self._history_cache:
            return self._history_cache[cache_key]

        ticker_obj = yf.Ticker(ticker)
        inclusive_end = (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        history = self._retry_yf_request(
            lambda: ticker_obj.history(start=start_date, end=inclusive_end, interval=interval, auto_adjust=False),
            f"{ticker} historical bars",
        )
        self._history_cache[cache_key] = history
        return history

    def get_technical_indicators(self, ticker: str, target_date: str = None) -> Dict[str, Any]:
        """
        Calculates indicators with strict point-in-time blindness.
        Data is truncated to never include anything after target_date.
        """
        # If backtesting, we pull a wider range then slice it to remain 'blind'
        if target_date:
            # Pull 1.5 years to ensure we have a full year of lead-up for the 200 SMA
            hist = self.get_historical_bars(ticker, "2023-06-01", target_date)
        else:
            hist = self._retry_yf_request(lambda: yf.Ticker(ticker).history(period="1y"), f"{ticker} 1y technicals")
        
        if hist.empty or len(hist) < 50:
            return {"error": f"Insufficient data for {ticker} as of {target_date or 'today'}"}
            
        current_price = float(hist['Close'].iloc[-1])
        
        # Volume Analysis
        current_volume = int(hist['Volume'].iloc[-1])
        avg_volume_10d = int(hist['Volume'].tail(10).mean())
        
        # Moving Averages
        sma_20 = float(hist['Close'].tail(20).mean())
        sma_50 = float(hist['Close'].tail(50).mean())
        sma_200 = float(hist['Close'].tail(200).mean()) if len(hist) >= 200 else None
        
        # Support/Resistance (Last 6 months relative to the end of hist)
        hist_6mo = hist.tail(126)
        support_6mo = float(hist_6mo['Low'].min())
        resistance_6mo = float(hist_6mo['High'].max())
        
        # Momentum
        price_1_week_ago = float(hist['Close'].iloc[-6]) if len(hist) > 5 else current_price
        roc_1w = ((current_price - price_1_week_ago) / price_1_week_ago) * 100
        
        return {
            "as_of_date": target_date or "Live",
            "current_price": current_price,
            "sma_20": round(sma_20, 2),
            "sma_50": round(sma_50, 2),
            "sma_200": round(sma_200, 2) if sma_200 else "N/A",
            "support_6mo": round(support_6mo, 2),
            "resistance_6mo": round(resistance_6mo, 2),
            "momentum_1_week_pct": round(roc_1w, 2),
            "volume_relative_10d": f"{round((current_volume / avg_volume_10d) * 100, 1)}%"
        }

    def get_recent_news(self, ticker: str, target_date: str = None) -> List[Dict[str, str]]:
        """
        FETCHING HISTORICAL NEWS: 
        WARNING: yfinance does NOT provide historical news. It only returns the live feed.
        To make the 2025 backtest viable, we need a historical news provider (e.g. Finnhub).
        """
        if target_date:
            # Placeholder: In a real backtest, we would call an API like Finnhub here
            # for news between (target_date - 7 days) and target_date.
            return [{"headline": "HISTORICAL NEWS PLACEHOLDER", "source": "System", "time": target_date}]
            
        ticker_obj = yf.Ticker(ticker)
        raw_news = self._retry_yf_request(lambda: ticker_obj.news, f"{ticker} recent news")
        formatted_news = []
        for item in raw_news[:10]:
            content = item.get("content", {})
            provider = content.get("provider", {})
            formatted_news.append({
                "headline": content.get("title", ""),
                "source": provider.get("displayName", "Unknown"),
                "time": content.get("pubDate", "")
            })
        return formatted_news

    def get_earnings_calendar(self, start_date: str, end_date: str) -> List[Dict[str, Any]]:
        """Yahoo Finance adapter implementation using local earnings cache."""
        if self.earnings_cache_generated_at and self.earnings_cache_generated_at > start_date:
            if not self._warned_unsafe_earnings_cache:
                print(
                    "Warning: earnings cache was generated after the requested backtest window; "
                    "ignoring cached earnings to avoid lookahead bias."
                )
                self._warned_unsafe_earnings_cache = True
            return []

        results = []
        for ticker, dates in self.earnings_cache.items():
            for date_str in dates:
                if start_date <= date_str <= end_date:
                    results.append({
                        "symbol": ticker,
                        "date": date_str
                    })
        return results

    def get_sec_filings(self, ticker: str, target_date: str = None) -> List[Dict[str, Any]]:
        """
        Fetches SEC filings for a ticker via Yahoo Finance.
        Ensures point-in-time integrity by filtering for filings on or before target_date.
        """
        try:
            if ticker not in self._sec_filings_cache:
                ticker_obj = yf.Ticker(ticker)
                raw_filings = self._retry_yf_request(lambda: ticker_obj.sec_filings, f"{ticker} SEC filings")
                self._sec_filings_cache[ticker] = raw_filings or []
            raw_filings = self._sec_filings_cache[ticker]
            if not raw_filings:
                return []
                
            formatted_filings = []
            for f in raw_filings:
                # yfinance returns date objects
                f_date = f.get("date")
                f_date_str = f_date.isoformat() if hasattr(f_date, "isoformat") else str(f_date)
                
                # Point-in-time filter
                if target_date and f_date_str > target_date:
                    continue
                    
                formatted_filings.append({
                    "date": f_date_str,
                    "type": f.get("type", "Unknown"),
                    "title": f.get("title", "SEC Filing"),
                    "url": f.get("edgarUrl", ""),
                    "api_source": "Yahoo Finance (SEC)"
                })
            
            # Return top 5 most recent available as of that date
            return formatted_filings[:5]
        except Exception as e:
            print(f"Error fetching SEC filings from Yahoo for {ticker}: {e}")
            return []

    def _retry_yf_request(self, fn, label: str, max_attempts: int = 5, base_delay: float = 1.5):
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except YFRateLimitError as exc:
                last_error = exc
                delay = base_delay * (2 ** (attempt - 1))
                print(f"[yfinance] Rate limited on {label}. Backing off for {delay:.1f}s (attempt {attempt}/{max_attempts})")
                time.sleep(delay)
            except Exception as exc:
                last_error = exc
                if "Too Many Requests" in str(exc):
                    delay = base_delay * (2 ** (attempt - 1))
                    print(f"[yfinance] Too Many Requests on {label}. Backing off for {delay:.1f}s (attempt {attempt}/{max_attempts})")
                    time.sleep(delay)
                    continue
                raise
        raise last_error
