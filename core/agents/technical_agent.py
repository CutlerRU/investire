from typing import Dict, Any, List
from core.models.domain import AgentSignal
from core.agents.base_agent import BaseAgent
from ports.database_port import DatabasePort
import json
from litellm import embedding
import os

class TechnicalAgent(BaseAgent):
    def __init__(self, llm_port, db_port: DatabasePort):
        super().__init__(name="Technical & Microstructure", llm_port=llm_port)
        self.db_port = db_port

    def analyze(self, ticker: str, context: Dict[str, Any]) -> AgentSignal:
        print(f"[{self.name}] Querying Golden Standards Database for Swing Trading Technical Setups...")
        
        # 1. Ask the vector database for the Golden Standards on Technical Setups
        try:
            EMBEDDING_MODEL = os.getenv("LITELLM_EMBEDDING_MODEL", "vertex_ai/text-embedding-004")
            LOCATION = os.getenv("VERTEX_LOCATION", "global")
            
            emb_response = embedding(
                model=EMBEDDING_MODEL,
                input=["What are the highest probability weekly swing trading technical setups involving moving averages (20, 50, 200 SMA), volume expansion, relative strength, and trend identification?"],
                vertex_location=LOCATION
            )
            vector = emb_response.data[0]["embedding"]
            # Fetch a comprehensive list of setups (utilizing the large context window)
            golden_rules_results = self.db_port.search_knowledge(vector, limit=20)
            golden_setups = "\n".join([f"- {r['content']}" for r in golden_rules_results])
            print(f"[{self.name}] Successfully retrieved {len(golden_rules_results)} technical setups from memory.")
        except Exception as e:
            print(f"[{self.name}] Warning: Could not reach vector DB ({e}). Relying on base knowledge.")
            golden_setups = "- Focus on trend alignment (Price > 20/50/200 SMA) and volume confirmation."

        # 2. Extract current technical data
        price_action = context.get("price_data", {})
        
        # 3. Build the prompt injecting the specific setups from the literature
        system_prompt = f"""You are the highly specialized Technical & Microstructure Swing-Trading Agent.
Your purpose is to analyze price action, volume trends, and identify high-probability weekly swing-trading setups.
You are evaluating the ticker: {ticker}.

You MUST strictly evaluate the current market data against these Golden Standard Technical Setups:
<golden_setups>
{golden_setups}
</golden_setups>

Current Market Data:
{json.dumps(price_action, indent=2)}

Instructions:
1. Compare the live data strictly against the golden setups provided.
2. If the data matches a setup (e.g., trend alignment, pullback to 50-day SMA, breakout on volume), output 'bullish' or 'bearish'.
3. If the data is choppy or does NOT clearly match a golden setup, you may output 'neutral' or 'no-trade'. 
4. Your rationale must explicitly name the technical setup you identified (or the lack thereof).

Output your verdict as a strict JSON matching the required schema.
"""
        user_prompt = f"Identify any valid technical day-trading setups for {ticker} based on the golden rules."
        
        return self.llm_port.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=AgentSignal
        )