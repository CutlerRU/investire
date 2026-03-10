import yfinance as yf
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# Re-using the universe from the backtest script
CORE_WATCHLIST = ["SPY", "QQQ", "NVDA", "AAPL", "TSLA", "BTC-USD", "MSFT", "AMZN", "META", "GOOGL"]
SP500_UNIVERSE = list(set([
    "UNH", "LLY", "JPM", "JNJ", "V", "PG", "XOM", "MA", "AVGO", "HD", "CVX", "MRK",
    "ABBV", "COST", "PEP", "KO", "ADBE", "WMT", "BAC", "TMO", "CSCO", "CRM",
    "PFE", "ACN", "ABT", "LIN", "NFLX", "AMD", "DIS", "TXN", "ORCL",
    "PM", "INTC", "UPS", "MS", "CAT", "LOW", "RTX", "AMAT", "BA", "IBM",
    "HON", "COP", "GE", "NEE", "QCOM", "SPGI", "GS", "DE", "PLD",
    "BLK", "INTU", "AXP", "ELV", "TJX", "AMGN", "ADI", "LMT",
    "SYK", "BKNG", "GILD", "MDLZ", "CB", "REGN",
    "VRTX", "MU", "PANW", "SNPS", "CDNS", "MAR", "KLAC", "APH", "LRCX",
    "CRWD", "MELI", "MSTR", "HOOD", "COIN", "PLTR", "SOFI", "AFRM", "UPST"
] + CORE_WATCHLIST))

CACHE_FILE = Path("storage/earnings_cache.json")

def fetch_earnings(ticker):
    print(f"Fetching earnings for {ticker}...")
    try:
        t = yf.Ticker(ticker)
        dates = t.earnings_dates
        if dates is not None and not dates.empty:
            return ticker, [d.strftime("%Y-%m-%d") for d in dates.index]
    except Exception as e:
        print(f"Error fetching {ticker}: {e}")
    return ticker, []

def main():
    if not CACHE_FILE.parent.exists():
        CACHE_FILE.parent.mkdir(parents=True)
        
    earnings_map = {}
    
    # Use threading to speed up fetching
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(fetch_earnings, ticker): ticker for ticker in SP500_UNIVERSE}
        for future in as_completed(futures):
            ticker, dates = future.result()
            if dates:
                earnings_map[ticker] = dates
                
    payload = {
        "_meta": {
            "generated_at": datetime.utcnow().strftime("%Y-%m-%d"),
            "source": "yfinance-live"
        },
        "earnings": earnings_map
    }

    with open(CACHE_FILE, "w") as f:
        json.dump(payload, f, indent=2)
    
    print(f"Successfully cached earnings for {len(earnings_map)} tickers to {CACHE_FILE}")

if __name__ == "__main__":
    main()
