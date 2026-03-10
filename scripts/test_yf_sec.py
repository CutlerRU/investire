import yfinance as yf
import json

def test_yfinance_sec():
    ticker = "NVDA"
    print(f"Fetching SEC filings for {ticker} via yfinance...")
    try:
        t = yf.Ticker(ticker)
        filings = t.sec_filings
        if filings:
            print(f"✅ Found {len(filings)} filings.")
            # Print the first one to see the format
            first_filing = filings[0].copy()
            # Convert date objects to strings for printing
            for key, value in first_filing.items():
                if hasattr(value, 'isoformat'):
                    first_filing[key] = value.isoformat()
            print(json.dumps(first_filing, indent=2))
        else:
            print("❌ No filings found via yfinance.")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_yfinance_sec()
