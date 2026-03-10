import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure the root directory is in the python path
sys.path.append(str(Path(__file__).parent.parent))

from adapters.market_data.fmp_adapter import FMPAdapter

def test_fmp_sec_filings():
    load_dotenv()
    print("🚀 Initializing FMP SEC Filing Sanity Check...")
    
    fmp = FMPAdapter()
    ticker = "NVDA"
    
    print(f"\n--- Fetching SEC Filings for {ticker} ---")
    try:
        filings = fmp.get_sec_filings(ticker)
        
        if not filings:
            print(f"❌ No filings found for {ticker}. Check your API key and permissions.")
            return

        print(f"✅ Successfully found {len(filings)} recent filings:")
        for f in filings:
            date = f.get("fillingDate", "Unknown Date")
            ftype = f.get("type", "Unknown Type")
            url = f.get("finalLink", "No Link")
            print(f" - [{date}] {ftype}: {url}")
            
        print("\n--- Point-in-Time Integrity Check ---")
        past_date = "2025-01-15"
        print(f"Filtering filings for on or before {past_date}...")
        historical_filings = fmp.get_sec_filings(ticker, target_date=past_date)
        print(f"✅ Found {len(historical_filings)} filings available as of {past_date}:")
        for f in historical_filings:
            print(f" - [{f.get('fillingDate')}] {f.get('type')}")

    except Exception as e:
        print(f"❌ FMP SEC Check Failed: {e}")

if __name__ == "__main__":
    test_fmp_sec_filings()
