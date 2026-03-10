from typing import List, Dict, Any
from core.models.domain import AgentSignal, CoordinatorDecision
from core.agents.base_agent import BaseAgent
from ports.database_port import DatabasePort
from ports.storage_port import StoragePort
import json
from math import isfinite

class CoordinatorAgent(BaseAgent):
    def __init__(self, llm_port, db_port: DatabasePort, storage_port: StoragePort, agents: List[BaseAgent]):
        super().__init__(name="Investment Committee", llm_port=llm_port)
        self.db_port = db_port
        self.storage_port = storage_port
        self.agents = agents
        
    def analyze(self, ticker: str, context: Dict[str, Any]) -> CoordinatorDecision:
        print(f"\n[Coordinator] Convening Investment Committee for {ticker}...")
        
        signals = []
        # 1. Ask each specialist agent for their analysis
        for agent in self.agents:
            print(f"[Coordinator] Asking {agent.name}...")
            # Ideally we would run these concurrently via asyncio
            signal = agent.analyze(ticker, context)
            signals.append(signal)
            
        # 2. Synthesize the results
        print(f"[Coordinator] All agents have reported. Synthesizing final decision...")
        
        system_prompt = f"""You are the 'Investment Committee' Coordinator Agent.
Your job is to synthesize signals from specialized agents into high-conviction trading decisions.

REFINED DECISION LOGIC:
1. TECHNICAL PRIMACY: If the Technical & Microstructure agent identifies a 'Golden' setup (Trend alignment across timeframes, High Relative Volume, and clear support), you have a 'Bias to Action'.
2. NEWS CONTEXT: Treat News as a 'Confirmation' or 'Warning' signal. If news is Neutral or 'Low-Quality/Retail-only', it should NOT block a high-confidence Technical setup. Only a major 'Bearish' headline (Earnings miss, Regulatory investigation, CEO departure) should veto a bullish Technical trend.
3. RISK ENFORCEMENT: The Risk Manager's stop-loss and position sizing logic is FINAL. If a trade is taken, it must have a defined stop-loss and a position size that risks exactly 2% of the account balance ($200 initially). 
4. CONVICTION: If you see alignment between Technicals and News, increase the overall score and position size. If Technicals are strong but News is slightly mixed, you may still enter with a 'Reduced Size' long/short.

Here is the current portfolio context:
{json.dumps(context.get('portfolio', {}), indent=2)}

Shortlist classification context:
{json.dumps(context.get('shortlist_review', {}), indent=2)}

Here are the signals from your specialized committee for {ticker}:
{json.dumps([s.model_dump() for s in signals], indent=2)}

Output your final decision as a strict JSON matching the CoordinatorDecision schema.
"""
        user_prompt = f"What is the final committee decision for {ticker}?"
        
        # 3. Get the final structured decision
        decision: CoordinatorDecision = self.llm_port.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=CoordinatorDecision
        )
        decision.ticker = ticker
        self._enforce_risk_parameters(decision, signals, context)
        
        # Override any hallucinated timestamp the LLM might have inserted
        from datetime import datetime
        decision.timestamp = datetime.utcnow()
        
        # 4. Save the writeup to storage so the user can read the logic later
        markdown_content = self._generate_markdown_writeup(ticker, signals, decision, context)
        self.storage_port.save_writeup(decision, markdown_content)
        
        print(f"[Coordinator] Decision reached: {decision.recommended_action.upper()} ({decision.final_bias}). Writeup saved.")
        return decision

    def _enforce_risk_parameters(self, decision: CoordinatorDecision, signals: List[AgentSignal], context: Dict[str, Any]) -> None:
        action = self._normalize_trade_action(decision.recommended_action)
        decision.recommended_action = action

        if action not in {"long", "short"}:
            decision.suggested_entry_price = None
            decision.suggested_position_size_usd = None
            decision.stop_loss_price = None
            decision.take_profit_target = None
            decision.final_bias = "neutral" if action == "no-trade" else decision.final_bias
            return

        price_data = context.get("price_data", {})
        portfolio = context.get("portfolio", {})
        entry_price = decision.suggested_entry_price or price_data.get("current_price")
        account_balance = float(portfolio.get("account_balance", 0.0) or 0.0)
        risk_pct = float(portfolio.get("max_risk_per_trade_pct", 0.02) or 0.02)
        default_risk_bps = max(int(risk_pct * 10000), 1)
        risk_signal = next((signal for signal in signals if signal.agent_name == "Risk Manager"), None)

        if not self._is_valid_price(entry_price):
            self._downgrade_to_no_trade(decision, "No valid entry price was available.")
            return

        decision.suggested_entry_price = round(float(entry_price), 4)
        stop_loss = risk_signal.stop_loss_price if risk_signal else decision.stop_loss_price
        if not self._is_valid_price(stop_loss):
            self._downgrade_to_no_trade(decision, "Risk controls did not produce a valid stop-loss.")
            return

        stop_loss = float(stop_loss)
        if action == "long" and stop_loss >= decision.suggested_entry_price:
            self._downgrade_to_no_trade(decision, "Long trade stop-loss must be below entry.")
            return
        if action == "short" and stop_loss <= decision.suggested_entry_price:
            self._downgrade_to_no_trade(decision, "Short trade stop-loss must be above entry.")
            return

        max_risk_bps = risk_signal.max_risk_bps if risk_signal and risk_signal.max_risk_bps is not None else decision.max_risk_bps
        max_risk_bps = max_risk_bps or default_risk_bps
        risk_budget_usd = account_balance * (max_risk_bps / 10000.0)
        per_share_risk = abs(decision.suggested_entry_price - stop_loss)

        if per_share_risk <= 0 or account_balance <= 0:
            self._downgrade_to_no_trade(decision, "Risk sizing inputs were invalid.")
            return

        computed_size = risk_budget_usd * decision.suggested_entry_price / per_share_risk
        requested_size = risk_signal.suggested_position_size_usd if risk_signal else decision.suggested_position_size_usd
        if requested_size is not None and self._is_valid_price(requested_size):
            computed_size = min(computed_size, float(requested_size))

        computed_size = min(computed_size, account_balance)
        if computed_size <= 0:
            self._downgrade_to_no_trade(decision, "Risk budget did not allow a positive position size.")
            return

        decision.stop_loss_price = round(stop_loss, 4)
        decision.suggested_position_size_usd = round(computed_size, 2)
        decision.max_risk_bps = int(max_risk_bps)
        if action == "long":
            decision.final_bias = "bullish"
        elif action == "short":
            decision.final_bias = "bearish"

    def _downgrade_to_no_trade(self, decision: CoordinatorDecision, reason: str) -> None:
        decision.recommended_action = "no-trade"
        decision.final_bias = "neutral"
        decision.suggested_entry_price = None
        decision.suggested_position_size_usd = None
        decision.stop_loss_price = None
        decision.take_profit_target = None
        decision.contingency_plan = f"{decision.contingency_plan} Risk override: {reason}".strip()

    def _normalize_trade_action(self, action: str) -> str:
        normalized = (action or "").strip().lower()
        if "no-trade" in normalized or normalized == "neutral":
            return "no-trade"
        if "watch" in normalized:
            return "watchlist"
        if "short" in normalized:
            return "short"
        if "long" in normalized:
            return "long"
        return "no-trade"

    def _is_valid_price(self, value: Any) -> bool:
        return isinstance(value, (int, float)) and isfinite(float(value)) and float(value) > 0
        
    def _generate_markdown_writeup(self, ticker: str, signals: List[AgentSignal], decision: CoordinatorDecision, raw_context: Dict[str, Any] = None) -> str:
        """Helper to format the raw data into a nice Markdown report."""
        md = f"## Executive Summary\n"
        md += f"**Overall Score:** {decision.overall_score}\n"
        md += f"**Time Horizon:** {decision.time_horizon}\n"
        
        if decision.recommended_action.lower() not in ["no-trade", "watchlist", "neutral"]:
            md += f"\n## Trade Execution Plan\n"
            md += f"- **Suggested Entry:** ${decision.suggested_entry_price}\n"
            md += f"- **Position Size:** ${decision.suggested_position_size_usd}\n"
            md += f"- **Stop Loss:** ${decision.stop_loss_price}\n"
            md += f"- **Take Profit Target:** ${decision.take_profit_target}\n"
            
        md += f"\n**Contingency:** {decision.contingency_plan}\n\n"
        
        md += f"## Committee Reports\n"
        for sig in signals:
            md += f"### {sig.agent_name} Agent\n"
            md += f"- **Signal:** {sig.signal.upper()}\n"
            md += f"- **Confidence:** {sig.confidence}\n"
            md += f"- **Rationale:** {sig.rationale}\n"
            
            if sig.sources:
                md += f"- **Sources Cited:**\n"
                for source in sig.sources:
                    name = source.get("headline", "Data Point")
                    origin = source.get("source", "Unknown")
                    api = source.get("api_source", "Unknown API")
                    md += f"  - *{name}* ({origin} via {api})\n"
            md += "\n"
            
        md += f"---\n\n## Debugging Context (Raw Data)\n"
        md += "```json\n"
        if raw_context:
            md += json.dumps(raw_context, indent=2)
        else:
            md += "{}"
        md += "\n```\n"
            
        return md
