import os
import sys
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv

# Ensure the root directory is in the python path
sys.path.append(str(Path(__file__).parent.parent))

from adapters.llm.litellm_adapter import LiteLLMAdapter
from adapters.database.postgres_adapter import PostgresAdapter
from adapters.storage.local_storage import LocalStorageAdapter
from adapters.market_data.yfinance_adapter import YahooFinanceAdapter
from adapters.market_data.aggregated_news_adapter import MultiSourceNewsAdapter

from core.agents.technical_agent import TechnicalAgent
from core.agents.news_agent import NewsMacroAgent
from core.agents.risk_agent import RiskManagerAgent
from core.agents.coordinator_agent import CoordinatorAgent

def test_trading_workflow():
    load_dotenv()
    print("Initializing System Adapters...")
    llm = LiteLLMAdapter()
    db = PostgresAdapter()
    storage = LocalStorageAdapter()
    market_data = YahooFinanceAdapter()
    news_service = MultiSourceNewsAdapter()
    
    print("Instantiating Specialized Agents...")
    tech_agent = TechnicalAgent(llm_port=llm, db_port=db)
    news_agent = NewsMacroAgent(llm_port=llm, db_port=db)
    risk_agent = RiskManagerAgent(llm_port=llm, db_port=db)
    
    print("Instantiating Coordinator...")
    # The Coordinator takes a list of agents to manage
    coordinator = CoordinatorAgent(
        llm_port=llm, 
        db_port=db, 
        storage_port=storage, 
        agents=[tech_agent, news_agent, risk_agent]
    )
    
    ticker = "NVDA"
    print(f"\n--- Fetching LIVE Aggregated Market Data for {ticker} ---")
    live_context = {
        "price_data": market_data.get_technical_indicators(ticker),
        "news": news_service.get_aggregated_news(ticker),
        "portfolio": {
            "account_balance": 10000.00,
            "max_risk_per_trade_pct": 0.02, # Willing to risk 2% ($200) per trade
            "current_positions": [],
            "strategy": "Weekly Swing Trade (Open Monday, Exit by Friday Close)"
        }
    }
    
    print(f"Current Price: ${live_context['price_data'].get('current_price')}")
    print(f"Found {len(live_context['news'])} unique news articles from multiple sources.")
    
    print(f"\n--- Starting Analysis for {ticker} ---")
    decision = coordinator.analyze(ticker, live_context)
    
    print("\n--- Final Decision Output ---")
    print(f"Ticker: {decision.ticker}")
    print(f"Action: {decision.recommended_action}")
    print(f"Bias: {decision.final_bias}")
    print(f"Risk Bps: {decision.max_risk_bps}")
    print(f"Writeup saved to: storage/writeups/")

if __name__ == "__main__":
    test_trading_workflow()
