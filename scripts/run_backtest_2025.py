import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Ensure the root directory is in the python path
sys.path.append(str(Path(__file__).parent.parent))

from adapters.llm.litellm_adapter import LiteLLMAdapter
from adapters.database.postgres_adapter import PostgresAdapter
from adapters.storage.local_storage import LocalStorageAdapter
from adapters.market_data.yfinance_adapter import YahooFinanceAdapter
from adapters.market_data.aggregated_news_adapter import MultiSourceNewsAdapter
from adapters.market_data.fmp_adapter import FMPAdapter

from core.agents.technical_agent import TechnicalAgent
from core.agents.news_agent import NewsMacroAgent
from core.agents.risk_agent import RiskManagerAgent
from core.agents.coordinator_agent import CoordinatorAgent
from core.agents.selector_agent import SelectorAgent
from core.agents.reviewer_agent import ReviewerAgent
from core.ml.live_features import build_live_feature_row
from core.ml.news_feature_cache import NewsFeatureCache
from core.ml.shortlist import build_candidate_shortlist
from core.ml.xgboost_pipeline import load_model, predict_scores

# Core Watchlist (Always reviewed by AI)
CORE_WATCHLIST = ["SPY", "QQQ", "NVDA", "AAPL", "TSLA", "BTC-USD", "MSFT", "AMZN", "META", "GOOGL"]

# S&P 500 Sub-list for scanning (approx 100 high volume ones to avoid rate limits)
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

def get_mondays_of_2025():
    """Generates a list of all Mondays in 2025."""
    mondays = []
    d = datetime(2025, 1, 6) # First Monday of 2025
    while d.year == 2025:
        mondays.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=7)
    return mondays

def normalize_trade_action(action: str) -> str:
    normalized = (action or "").strip().lower()
    if "short" in normalized:
        return "short"
    if "long" in normalized:
        return "long"
    return "no-trade"

def run_backtest():
    load_dotenv()
    print("🚀 Initializing 2025 Historical Backtest...")
    
    # Init Adapters
    llm = LiteLLMAdapter()
    db = PostgresAdapter()
    storage = LocalStorageAdapter()
    market_data = YahooFinanceAdapter()
    news_service = MultiSourceNewsAdapter()
    fmp_market_data = FMPAdapter()
    model_path = Path("storage/models/xgboost_model.json")
    ml_model = load_model(str(model_path)) if model_path.exists() else None
    short_model_path = Path("storage/models/xgboost_short_model.json")
    ml_short_model = load_model(str(short_model_path)) if short_model_path.exists() else None
    news_cache = NewsFeatureCache()
    
    # Init Agents
    selector = SelectorAgent(llm_port=llm)
    reviewer = ReviewerAgent(llm_port=llm, db_port=db)
    tech_agent = TechnicalAgent(llm_port=llm, db_port=db)
    news_agent = NewsMacroAgent(llm_port=llm, db_port=db)
    risk_agent = RiskManagerAgent(llm_port=llm, db_port=db)
    coordinator = CoordinatorAgent(llm_port=llm, db_port=db, storage_port=storage, agents=[tech_agent, news_agent, risk_agent])
    
    # Portfolio State
    portfolio = {
        "balance": 10000.00,
        "history": []
    }
    
    mondays = get_mondays_of_2025()
    
    print(f"Starting Q2 simulation for 2025 (Weeks 13-26)...")
    
    weekly_count = 0
    monthly_trade_history = []
    
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def analyze_ticker_parallel(ticker, monday, friday, earnings_tickers, spy_context, portfolio_balance, ticker_data, shortlist_label=None):
        print(f"Analyzing {ticker}...")
        try:
            news_items = news_service.get_aggregated_news(ticker, target_date=monday)
            news_annotation = news_cache.get_or_compute(ticker, monday, news_items)
            context = {
                "price_data": ticker_data,
                "news": news_items,
                "news_annotation": news_annotation,
                "shortlist_review": shortlist_label or {},
                "portfolio": {
                    "account_balance": portfolio_balance,
                    "max_risk_per_trade_pct": 0.02,
                    "strategy": "Weekly Swing Trade (Options Focus)"
                },
                "market_context": spy_context,
                "is_earnings_week": ticker in earnings_tickers
            }
            
            decision = coordinator.analyze(ticker, context)
            return ticker, decision, context
        except Exception as e:
            print(f"Error analyzing {ticker}: {e}")
            return ticker, None, None

    def get_earnings_calendar_for_week(start_date, end_date):
        if fmp_market_data.api_key:
            try:
                return fmp_market_data.get_earnings_calendar(start_date, end_date)
            except Exception as exc:
                print(f"[System] FMP earnings lookup failed, falling back to local cache: {exc}")
        return market_data.get_earnings_calendar(start_date, end_date)

    # Running Q2: 13th Monday to 26th Monday
    for monday in mondays[12:25]:
        weekly_count += 1
        friday = (datetime.strptime(monday, "%Y-%m-%d") + timedelta(days=4)).strftime("%Y-%m-%d")
        print(f"\n📅 WEEK OF: {monday}")
        
        # 0. Fetch SPY Market Context
        spy_context = market_data.get_technical_indicators("SPY", target_date=monday)
        
        # 1. Fetch Earnings Calendar for the week
        print(f"[System] Fetching Earnings for the week...")
        earnings_this_week = get_earnings_calendar_for_week(monday, friday)
        earnings_tickers = [e.get("symbol") for e in earnings_this_week if e.get("symbol") in SP500_UNIVERSE]
        
        # 2. Fast Heuristic Filter (Non-AI)
        print(f"[System] Scanning universe of {len(SP500_UNIVERSE)} assets...")
        candidates = {}
        
        def fetch_indicators(ticker):
            try:
                indicators = market_data.get_technical_indicators(ticker, target_date=monday)
                return ticker, indicators
            except:
                return ticker, None

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(fetch_indicators, t): t for t in SP500_UNIVERSE}
            for future in as_completed(futures):
                ticker, indicators = future.result()
                if indicators and "error" not in indicators:
                    score = 0
                    if ticker in earnings_tickers: score += 50
                    if indicators.get("sma_50") and indicators.get("current_price") > indicators["sma_50"]:
                        score += 10
                    candidates[ticker] = {"data": indicators, "heuristic_score": score}

        # Sort by heuristic score
        sorted_by_score = sorted(candidates, key=lambda x: candidates[x]["heuristic_score"], reverse=True)
        
        # BUILD THE MIX: 
        final_candidates_tickers = [t for t in CORE_WATCHLIST if t in candidates]
        for t in sorted_by_score:
            if len(final_candidates_tickers) >= 30:
                break
            if t not in final_candidates_tickers:
                final_candidates_tickers.append(t)
        
        final_candidates_data = {t: candidates[t]["data"] for t in final_candidates_tickers}
        
        print(f"[System] Combined Selection (Core + Hot): {', '.join(final_candidates_tickers)}")

        selected_tickers = final_candidates_tickers[:10]
        if ml_model:
            candidate_rows = []
            earnings_set = set(earnings_tickers)
            for ticker in final_candidates_tickers:
                news_items = news_service.get_aggregated_news(ticker, target_date=monday)
                annotation_summary = news_cache.get_or_compute(ticker, monday, news_items)
                feature_frame = build_live_feature_row(
                    ticker=ticker,
                    as_of_date=monday,
                    price_data=candidates[ticker]["data"],
                    market_context=spy_context,
                    news_items=news_items,
                    earnings_tickers=earnings_set,
                    news_cache=news_cache,
                )
                long_scores, short_scores = predict_scores(ml_model, feature_frame, short_model=ml_short_model)
                candidate_rows.append(
                    {
                        "ticker": ticker,
                        "long_score": float(long_scores.iloc[0]),
                        "short_score": float(short_scores.iloc[0]),
                        "percentile": float(long_scores.rank(pct=True).iloc[0]),
                        "price_snapshot": candidates[ticker]["data"],
                        "feature_snapshot": feature_frame.iloc[0].to_dict(),
                        "annotation_summary": annotation_summary,
                    }
                )

            shortlist = build_candidate_shortlist(candidate_rows, long_count=20, short_count=20)
            review = selector.classify_shortlist(
                as_of_date=monday,
                long_candidates=shortlist["long_candidates"],
                short_candidates=shortlist["short_candidates"],
                market_context=spy_context,
            )
            promoted = [
                classification.ticker
                for classification in review.classifications
                if classification.execution_recommendation == "promote"
            ]
            watchlist = [
                classification.ticker
                for classification in review.classifications
                if classification.execution_recommendation == "hold_for_watchlist"
            ]
            selected_tickers = promoted[:10]
            if not selected_tickers:
                selected_tickers = watchlist[:10]

            print(f"[System] ML shortlist longs: {', '.join(candidate.ticker for candidate in shortlist['long_candidates'][:10])}")
            print(f"[System] ML shortlist shorts: {', '.join(candidate.ticker for candidate in shortlist['short_candidates'][:10])}")
            print(f"[System] LLM promoted candidates: {', '.join(selected_tickers) if selected_tickers else 'None'}")
        
        # 4. Detailed analysis and trade execution (Parallelized AI analysis)
        weekly_trades = []
        
        analysis_results = []
        shortlist_labels = {}
        with ThreadPoolExecutor(max_workers=5) as executor:
            if ml_model:
                shortlist_labels = {
                    classification.ticker: classification.model_dump()
                    for classification in review.classifications
                }
            futures = {
                executor.submit(
                    analyze_ticker_parallel,
                    ticker,
                    monday,
                    friday,
                    earnings_tickers,
                    spy_context,
                    portfolio["balance"],
                    candidates[ticker]["data"],
                    shortlist_labels.get(ticker),
                ): ticker
                for ticker in selected_tickers
            }
            for future in as_completed(futures):
                analysis_results.append(future.result())

        for ticker, decision, context in analysis_results:
            if not decision: continue

            # Widen the filter to catch 'LONG (REDUCED SIZE)', etc.
            action = normalize_trade_action(decision.recommended_action)
            if action in {"long", "short"}:
                # Execute simulation
                entry_price = (decision.suggested_entry_price or context["price_data"]["current_price"]) * 1.001 
                weekly_range = market_data.get_price_range(ticker, monday, friday)
                exit_price_raw = weekly_range["close"]
                exit_price = exit_price_raw * 0.999
                
                change_pct = (exit_price - entry_price) / entry_price
                if action == "short":
                    change_pct = -change_pct
                
                # Apply 5x Leverage
                leverage = 5.0
                change_pct_leveraged = change_pct * leverage
                
                stop_hit = False
                if decision.stop_loss_price:
                    if (action == "long" and weekly_range["low"] <= decision.stop_loss_price) or \
                       (action == "short" and weekly_range["high"] >= decision.stop_loss_price):
                        stop_hit = True
                        change_pct_leveraged = -0.02 # Limit loss to 2% risk limit
                
                profit_loss = (decision.suggested_position_size_usd or 200.0) * (change_pct_leveraged / 0.02 if stop_hit else change_pct_leveraged)
                if stop_hit: profit_loss = - (portfolio["balance"] * 0.02)
                
                portfolio["balance"] += profit_loss
                trade_result = {"ticker": ticker, "p_l": profit_loss, "stop_hit": stop_hit}
                weekly_trades.append(trade_result)
                monthly_trade_history.append(trade_result)
                print(f"Result for {ticker}: {'LOSS' if profit_loss < 0 else 'PROFIT'} of ${profit_loss:.2f}")

        portfolio["history"].append({"week": monday, "balance": portfolio["balance"]})
        
        # Monthly Review
        if weekly_count % 4 == 0:
            month_name = f"Month {weekly_count // 4}"
            reviewer.review_month(month_name, monthly_trade_history)
            monthly_trade_history = []

    print(f"\n🏁 BACKTEST COMPLETE. Final Balance: ${portfolio['balance']:.2f}")

if __name__ == "__main__":
    run_backtest()
