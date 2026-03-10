from typing import Dict, Any, List
from core.models.domain import AgentSignal
from core.agents.base_agent import BaseAgent
from ports.database_port import DatabasePort
import json

class NewsMacroAgent(BaseAgent):
    def __init__(self, llm_port, db_port: DatabasePort):
        super().__init__(name="News & Macro", llm_port=llm_port)
        self.db_port = db_port

    def analyze(self, ticker: str, context: Dict[str, Any]) -> AgentSignal:
        news_data = context.get("news", [])
        news_annotation = context.get("news_annotation", {})
        
        system_prompt = f"""You are the News & Macro Agent.
Your purpose is to understand what is happening in the world that could move sectors, indexes, and individual names.
You are evaluating the ticker: {ticker}.

Analyze the following aggregated news from multiple API sources (Yahoo, Finnhub, Massive/Polygon, FMP, SEC filings):
{json.dumps(news_data, indent=2)}

Structured annotation summary:
{json.dumps(news_annotation, indent=2)}

CRITICAL INSTRUCTIONS:
1. DATA CORROBORATION: Look for consensus across different sources. Use `corroboration_count`, `corroborating_sources`, and `api_sources` when present to weight repeated catalysts more heavily.
2. SOURCE QUALITY: Weight primary reports (SEC, Fed, major wire services) higher than analyst opinion or retail blogs (Motley Fool, Seeking Alpha).
2b. ANNOTATION USAGE: Treat the structured annotation as a compact summary of sentiment, catalyst type, novelty, expectation gap, and squeeze risk. Use it to speed up your reasoning, but verify it against the raw article bundle.
3. CITATIONS: In your rationale, you MUST cite your sources. Example: "(Source: Reuters via Yahoo Finance)".
4. HEDGING: Identify both bullish and bearish news. Do not ignore one side.

Output your verdict as a strict JSON matching the required schema. Include the top 3-5 most important articles in the 'sources' field of the JSON.
"""
        user_prompt = f"Provide your macro analysis, corroborated signal, and citations for {ticker}."
        
        return self.llm_port.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=AgentSignal
        )
