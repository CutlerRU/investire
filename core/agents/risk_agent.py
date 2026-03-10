from typing import Dict, Any, List
from core.models.domain import AgentSignal
from core.agents.base_agent import BaseAgent
from ports.database_port import DatabasePort
import json
from litellm import embedding
import os

class RiskManagerAgent(BaseAgent):
    def __init__(self, llm_port, db_port: DatabasePort):
        super().__init__(name="Risk Manager", llm_port=llm_port)
        self.db_port = db_port

    def analyze(self, ticker: str, context: Dict[str, Any]) -> AgentSignal:
        print(f"[{self.name}] Querying Golden Standards Database for Risk Rules...")
        
        # 1. Ask the vector database for the Golden Standards on Risk Management
        try:
            EMBEDDING_MODEL = os.getenv("LITELLM_EMBEDDING_MODEL", "vertex_ai/text-embedding-004")
            LOCATION = os.getenv("VERTEX_LOCATION", "global")
            
            emb_response = embedding(
                model=EMBEDDING_MODEL,
                input=["What are the strict rules for position sizing, maximum loss, stopping out, and avoiding account blowups?"],
                vertex_location=LOCATION
            )
            vector = emb_response.data[0]["embedding"]
            golden_rules_results = self.db_port.search_knowledge(vector, limit=20)
            golden_rules = "\n".join([r["content"] for r in golden_rules_results])
        except Exception as e:
            print(f"[{self.name}] Warning: Could not reach vector DB ({e}). Relying on base knowledge.")
            golden_rules = "Honor stop losses. Do not risk more than 1-2% of account capital on a single trade."

        # 2. Extract current portfolio context (if available, otherwise use defaults)
        portfolio_context = context.get("portfolio", {
            "current_drawdown": 0.0,
            "existing_exposure_to_sector": "Low",
            "volatility_environment": "Normal"
        })

        # 3. Build the prompt injecting the vector DB rules
        system_prompt = f"""You are the strict Risk Manager Agent.
Your mandate is to enable profitable trades while ensuring capital preservation.
You are evaluating a potential trade for the ticker: {ticker}.

PRIMARY RESPONSIBILITIES:
1. DEFINE RISK: Identify a logical, technical stop-loss level (e.g., below recent swing low, below 20-day SMA, or a fixed % if no clear level exists).
2. CALCULATE SIZE: Based on a strict 2% account risk limit ($200 initially), suggest an appropriate position size. If volatility is high, suggest a 'Reduced Size' (1% risk).
3. FILTER 'STUPID' TRADES: Only signal 'No-Trade' if the trade has NO logical stop-loss within reasonable distance, or if it directly violates the Golden Rules below.

GOLDEN RULES FROM LITERATURE:
{golden_rules}

PORTFOLIO & MARKET STATE:
{json.dumps(portfolio_context, indent=2)}

TECHNICALS & NEWS:
{json.dumps(context.get('price_data', {}))}

Output 'Bullish/Bearish' to approve the trade direction, or 'Neutral' if the trade is safe but unexciting. 
Output 'No-Trade' ONLY if it violates a core capital preservation rule.
Return your answer as strict JSON matching the required schema, and populate:
- stop_loss_price with a numeric stop
- suggested_position_size_usd with the risk-adjusted notional size
- max_risk_bps with 100 for reduced size or 200 for standard risk
"""
        user_prompt = f"Evaluate the risk of trading {ticker} right now."
        
        return self.llm_port.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=AgentSignal
        )
