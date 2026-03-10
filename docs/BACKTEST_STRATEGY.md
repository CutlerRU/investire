# 2025 Weekly Backtest & Strategy Evolution Plan

## 1. Objective
To simulate a 52-week trading year (January 2025 – December 2025) starting with a $10,000 budget. The system will make decisions every Monday morning and evaluate profit/loss (P/L) every Friday evening.

## 2. Component Upgrades

### A. The Selection (Scanner) Agent
Right now, we must manually give the AI a ticker. We need a **SelectorAgent** that:
- Input: A list of 30 "High Volume" assets (e.g., SPY, QQQ, NVDA, AAPL, TSLA, BTC, GLD, USO).
- Task: Quick technical scan of all 30 assets.
- Output: Top 3 tickers with the clearest "Golden Setup" for the coming week.

### B. The "Time Machine" Adapter
We will create a `BacktestMarketData` adapter that enforces **Point-in-Time** integrity:
- If the current "Backtest Clock" is Jan 13, 2025, the adapter **MUST NOT** return any price or news data from after that exact timestamp.
- It will pull 1 year of "historical context" relative to that specific Monday.

### C. News Net Expansion
- **Increase Volume:** Update the adapter to pull up to 50 headlines.
- **Deduplication:** Use a simple similarity check to remove redundant articles (e.g., the same Reuters headline reposted by 10 outlets).
- **Source Weighting:** Force the `NewsMacroAgent` to specifically hunt for "Catalysts" (Earnings, Fed Meetings, Product Launches) rather than just general sentiment.

## 3. The 52-Week Execution Loop
1.  **Monday 09:30 AM:** 
    - `SelectorAgent` picks top 3 tickers.
    - `Committee` (Tech, News, Risk) analyzes each ticker.
    - `Coordinator` allocates budget (e.g., $100 per trade).
2.  **Friday 04:00 PM:**
    - Script fetches the Friday closing price.
    - Calculates P/L including "Stop Loss" hits during the week.
    - Updates the `$1,000` account balance.

## 4. The Learning & Training Loop
To "train" the models from mistakes without expensive fine-tuning:
- **The Critic:** At the end of every month, a specialized `ReviewerAgent` analyzes all `NO-TRADE` decisions and all `LOSS` trades.
- **The Memory:** The Critic identifies why the model failed (e.g., "Ignored 200 SMA," "Fell for news hype").
- **Knowledge Injection:** These lessons are saved as `StrategyMemory` in the Postgres database.
- **Retrieval:** The `RiskManager` and `TechnicalAgent` will now query **20 Golden Rules + 10 Lessons Learned** before every trade.

## 5. Success Metrics
- **Sharpe Ratio:** Is the return worth the volatility?
- **Win Rate:** Aiming for >55% with a 2:1 Reward-to-Risk ratio.
- **Max Drawdown:** Did the account ever dip below $800?

---

## 6. Implementation Roadmap
1. **Phase 1:** Update `MarketDataPort` and `YahooFinanceAdapter` for historical date support.
2. **Phase 2:** Build the `SelectorAgent` and asset universe.
3. **Phase 3:** Write the `scripts/run_backtest_2025.py` orchestration script.
4. **Phase 4:** Implement the "Critic" feedback loop to the Postgres DB.
