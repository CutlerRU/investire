import os
import requests
from dotenv import load_dotenv

def test_fmp_endpoints():
    load_dotenv()
    api_key = os.getenv("FMP_API_KEY")
    ticker = "NVDA"
    
    endpoints = [
        ("Quote", f"https://financialmodelingprep.com/api/v3/quote/{ticker}"),
        ("Earnings Cal", "https://financialmodelingprep.com/api/v3/earning_calendar"),
        ("Stock News", f"https://financialmodelingprep.com/api/v3/stock_news?tickers={ticker}&limit=1"),
        ("SEC Filings", f"https://financialmodelingprep.com/api/v3/sec_filings/{ticker}?limit=1"),
        ("Press Releases", f"https://financialmodelingprep.com/api/v3/press-releases/{ticker}?limit=1")
    ]
    
    print(f"Testing FMP API Key: {api_key[:5]}...{api_key[-5:]}")
    
    for name, url in endpoints:
        params = {"apikey": api_key}
        try:
            response = requests.get(url, params=params)
            status = response.status_code
            print(f"[{status}] {name}")
            if status != 200:
                print(f"   Reason: {response.text}")
        except Exception as e:
            print(f"[ERROR] {name}: {e}")

if __name__ == "__main__":
    test_fmp_endpoints()
