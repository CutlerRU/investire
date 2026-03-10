import yfinance as yf
import json
from datetime import datetime

tickers = ["NVDA", "AAPL", "MSFT"]
earnings_data = {}

for ticker in tickers:
    print(f"Fetching for {ticker}...")
    t = yf.Ticker(ticker)
    try:
        # ticker.calendar often contains the next earnings date
        # ticker.earnings_dates contains historical and future
        dates = t.earnings_dates
        if dates is not None and not dates.empty:
            # Convert index (Timestamp) to string
            earnings_data[ticker] = [d.strftime("%Y-%m-%d") for d in dates.index]
            print(f"Found {len(earnings_data[ticker])} dates for {ticker}")
        else:
            print(f"No earnings dates found for {ticker}")
    except Exception as e:
        print(f"Error for {ticker}: {e}")

print(json.dumps(earnings_data, indent=2))
