import os
import requests
from typing import List, Dict, Any

class FMPAdapter:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("FMP_API_KEY")
        self.base_url = "https://financialmodelingprep.com/stable"

    def get_earnings_calendar(self, start_date: str, end_date: str) -> List[Dict[str, Any]]:
        """Fetches the earnings calendar for a specific date range using stable endpoint."""
        url = f"{self.base_url}/earnings-calendar"
        params = {
            "from": start_date,
            "to": end_date,
            "apikey": self.api_key
        }
        try:
            response = requests.get(url, params=params, timeout=20)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"Error fetching earnings from FMP Stable: {e}")
            return []

    def get_sec_filings(self, ticker: str, target_date: str = None) -> List[Dict[str, Any]]:
        """Fetches SEC filings using stable endpoint."""
        url = f"{self.base_url}/sec-filings-financials"
        params = {
            "symbol": ticker.upper(),
            "limit": 5,
            "apikey": self.api_key
        }
        try:
            response = requests.get(url, params=params, timeout=20)
            response.raise_for_status()
            filings = response.json()
            
            if target_date:
                filings = [f for f in filings if f.get("fillingDate", "") <= target_date]
                
            return filings
        except Exception as e:
            print(f"Error fetching SEC filings from FMP Stable: {e}")
            return []

    # Other MarketDataPort methods would be implemented here or delegated
    def get_current_price(self, ticker: str, target_date: str = None) -> float: pass
    def get_technical_indicators(self, ticker: str, target_date: str = None) -> Dict[str, Any]: pass
    def get_recent_news(self, ticker: str, target_date: str = None) -> list[Dict[str, str]]: pass
