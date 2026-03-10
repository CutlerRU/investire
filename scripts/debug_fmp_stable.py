import os
import requests
from dotenv import load_dotenv

def test_fmp_stable_endpoints():
    load_dotenv()
    api_key = os.getenv("FMP_API_KEY")
    ticker = "NVDA"
    
    # Using the new /stable/ prefix as per 2026 documentation
    endpoints = [
        ("Quote (Stable)", f"https://financialmodelingprep.com/stable/quote/{ticker}"),
        ("Earnings Cal (Stable)", "https://financialmodelingprep.com/stable/earnings-calendar"),
        ("Stock News (Stable)", f"https://financialmodelingprep.com/stable/news/stock?symbols={ticker}&limit=1"),
        ("SEC Filings (Stable)", f"https://financialmodelingprep.com/stable/sec-filings-financials?symbol={ticker}&limit=1"),
        ("Press Releases (Stable)", f"https://financialmodelingprep.com/stable/news/press-releases-latest?symbol={ticker}&limit=1")
    ]
    
    print(f"Testing FMP STABLE API Key: {api_key[:5]}...{api_key[-5:]}")
    
    for name, url in endpoints:
        params = {"apikey": api_key}
        try:
            response = requests.get(url, params=params)
            status = response.status_code
            print(f"[{status}] {name}")
            if status != 200:
                print(f"   Reason: {response.text}")
            else:
                # Print a small snippet of data to confirm it is not empty
                data = response.json()
                print(f"   Success! Data snippet: {str(data)[:100]}...")
        except Exception as e:
            print(f"[ERROR] {name}: {e}")

if __name__ == "__main__":
    test_fmp_stable_endpoints()
