import os
import requests
from typing import List, Dict, Any
from datetime import datetime, timedelta
from adapters.market_data.yfinance_adapter import YahooFinanceAdapter
from adapters.market_data.fmp_adapter import FMPAdapter

class MultiSourceNewsAdapter:
    """
    Orchestrates news retrieval from multiple APIs (Yahoo, Finnhub, Massive/Polygon, FMP),
    deduplicates results, and provides a unified list for the agents.
    """
    def __init__(self, finnhub_key: str = None, massive_key: str = None, fmp_key: str = None):
        self.finnhub_key = finnhub_key or os.getenv("FINNHUB_API_KEY")
        # Support both new and old env variable names for Massive/Polygon
        self.massive_key = massive_key or os.getenv("MASSIVE_API_KEY") or os.getenv("POLYGON_API_KEY")
        self.fmp_key = fmp_key or os.getenv("FMP_API_KEY")
        self.yf_adapter = YahooFinanceAdapter()
        self.fmp_adapter = FMPAdapter(api_key=self.fmp_key) if self.fmp_key else None
        self._news_cache: Dict[tuple[str, str | None, int], List[Dict[str, str]]] = {}

    def get_aggregated_news(self, ticker: str, target_date: str = None, limit_per_source: int = 20) -> List[Dict[str, str]]:
        cache_key = (ticker, target_date, limit_per_source)
        if cache_key in self._news_cache:
            return self._news_cache[cache_key]

        all_news = []
        
        # 1. Get News from Yahoo Finance (Free, Current only)
        # Skip if target_date is set (backtesting) to avoid irrelevant current news
        if not target_date:
            try:
                yf_news = self.yf_adapter.get_recent_news(ticker)
                for item in yf_news:
                    item["api_source"] = "Yahoo Finance"
                all_news.extend(yf_news)
            except Exception as e:
                print(f"Error fetching Yahoo news for {ticker}: {e}")

        # 2. Get News from Finnhub (Historical + Company Specific)
        if self.finnhub_key:
            try:
                fh_news = self._get_finnhub_news(ticker, target_date, limit_per_source)
                all_news.extend(fh_news)
            except Exception as e:
                print(f"Error fetching Finnhub news for {ticker}: {e}")

        # 3. Get News from Massive (formerly Polygon.io)
        if self.massive_key:
            try:
                massive_news = self._get_massive_news(ticker, target_date, limit_per_source)
                all_news.extend(massive_news)
            except Exception as e:
                print(f"Error fetching Massive news for {ticker}: {e}")

        # 4. Get FMP articles when available.
        if self.fmp_key:
            try:
                fmp_news = self._get_fmp_news(ticker, target_date, limit_per_source)
                all_news.extend(fmp_news)
            except Exception as e:
                print(f"FMP news error for {ticker}: {e}")

        # 5. Pull official filings separately so the News agent sees authoritative catalysts.
        try:
            official_filings = self._get_official_filings(ticker, target_date)
            all_news.extend(official_filings)
        except Exception as e:
            print(f"Error fetching official filings for {ticker}: {e}")

        # 6. Deduplicate and annotate corroboration.
        deduped = self._deduplicate_news(all_news)
        self._news_cache[cache_key] = deduped
        return deduped

    def _get_fmp_news(self, ticker: str, target_date: str = None, limit: int = 20) -> List[Dict[str, str]]:
        # FMP Stock News API using the new /stable/ prefix
        url = f"https://financialmodelingprep.com/stable/news/stock"
        params = {
            "symbols": ticker.upper(),
            "limit": limit,
            "apikey": self.fmp_key
        }
        
        if target_date:
            end_dt = datetime.strptime(target_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=7)
            params["from"] = start_dt.strftime("%Y-%m-%d")
            params["to"] = target_date

        res = requests.get(url, params=params, timeout=20)
        res.raise_for_status()
        data = res.json()
        
        results = []
        for item in data:
            results.append({
                "headline": item.get("title", ""),
                "summary": item.get("text", ""),
                "source": item.get("site", "FMP"),
                "time": item.get("publishedDate", ""),
                "api_source": "FinancialModelingPrep (FMP Stable)"
            })
        return results

    def _get_finnhub_news(self, ticker: str, target_date: str = None, limit: int = 20) -> List[Dict[str, str]]:
        if target_date:
            end_dt = datetime.strptime(target_date, "%Y-%m-%d")
        else:
            end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=7)
        
        url = "https://finnhub.io/api/v1/company-news"
        params = {
            "symbol": ticker.upper(),
            "from": start_dt.strftime("%Y-%m-%d"),
            "to": end_dt.strftime("%Y-%m-%d"),
            "token": self.finnhub_key
        }
        res = requests.get(url, params=params, timeout=20)
        res.raise_for_status()
        data = res.json()
        
        results = []
        for item in data[:limit]:
            dt = datetime.fromtimestamp(item.get("datetime", 0))
            results.append({
                "headline": item.get("headline", ""),
                "summary": item.get("summary", ""),
                "source": item.get("source", "Unknown"),
                "time": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "api_source": "Finnhub"
            })
        return results

    def _get_massive_news(self, ticker: str, target_date: str = None, limit: int = 20) -> List[Dict[str, str]]:
        # Massive (formerly Polygon.io) Ticker News API
        url = f"https://api.polygon.io/v2/reference/news"
        params = {
            "ticker": ticker.upper(),
            "limit": limit,
            "apiKey": self.massive_key
        }
        if target_date:
            params["published_utc.lte"] = target_date
            
        res = requests.get(url, params=params, timeout=20)
        res.raise_for_status()
        data = res.json().get("results", [])
        
        results = []
        for item in data:
            results.append({
                "headline": item.get("title", ""),
                "summary": item.get("description", ""),
                "source": item.get("publisher", {}).get("name", "Unknown"),
                "time": item.get("published_utc", ""),
                "api_source": "Massive"
            })
        return results

    def _deduplicate_news(self, news_list: List[Dict[str, str]]) -> List[Dict[str, str]]:
        grouped_news: Dict[str, Dict[str, str]] = {}
        for item in news_list:
            headline = item.get("headline", "").strip()
            if not headline:
                continue

            norm_headline = self._normalize_headline(headline)
            if norm_headline not in grouped_news:
                grouped_news[norm_headline] = {
                    **item,
                    "corroboration_count": 1,
                    "corroborating_sources": [item.get("source", "Unknown")],
                    "api_sources": [item.get("api_source", "Unknown")]
                }
                continue

            existing = grouped_news[norm_headline]
            existing["corroboration_count"] += 1
            source = item.get("source", "Unknown")
            api_source = item.get("api_source", "Unknown")
            if source not in existing["corroborating_sources"]:
                existing["corroborating_sources"].append(source)
            if api_source not in existing["api_sources"]:
                existing["api_sources"].append(api_source)

        return sorted(grouped_news.values(), key=lambda item: item.get("corroboration_count", 1), reverse=True)

    def _get_official_filings(self, ticker: str, target_date: str = None) -> List[Dict[str, str]]:
        filings = []
        for filing in self.yf_adapter.get_sec_filings(ticker, target_date=target_date):
            filings.append({
                "headline": f"{ticker.upper()} {filing.get('type', 'SEC Filing')}: {filing.get('title', 'SEC Filing')}",
                "summary": filing.get("title", "SEC Filing"),
                "source": "SEC",
                "time": filing.get("date", ""),
                "api_source": filing.get("api_source", "Yahoo Finance (SEC)")
            })

        if self.fmp_adapter:
            for filing in self.fmp_adapter.get_sec_filings(ticker, target_date=target_date):
                filings.append({
                    "headline": f"{ticker.upper()} {filing.get('type', 'SEC Filing')}: {filing.get('title', filing.get('finalLink', 'SEC Filing'))}",
                    "summary": filing.get("finalLink", ""),
                    "source": "SEC",
                    "time": filing.get("fillingDate", ""),
                    "api_source": "FinancialModelingPrep (SEC)"
                })

        return filings

    def _normalize_headline(self, headline: str) -> str:
        normalized = headline.lower().strip()
        for char in [",", ".", ":", ";", "'", "\"", "(", ")", "[", "]"]:
            normalized = normalized.replace(char, "")
        return " ".join(normalized.split())
