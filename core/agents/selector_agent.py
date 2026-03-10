from typing import List, Dict, Any
from core.agents.base_agent import BaseAgent
from core.models.domain import AgentSignal, CandidateClassification, CandidateOpportunity, ShortlistReview
from ports.llm_port import LLMPort
import json

class SelectorAgent(BaseAgent):
    def __init__(self, llm_port: LLMPort):
        super().__init__(name="Asset Selector", llm_port=llm_port)

    def analyze_universe(self, tickers: List[str], universe_data: Dict[str, Any], spy_context: Dict[str, Any] = None) -> List[str]:
        """
        Analyzes a list of tickers and high-level technicals to pick a DYNAMIC number
        of the most promising setups (between 3 and 10) for the week.
        """
        print(f"[{self.name}] Analyzing asset universe of {len(tickers)} tickers...")
        
        system_prompt = f"""You are the Asset Selection Agent. 
Your job is to look at a broad list of stocks, indices, and commodities and select the highest probability setups for a weekly swing trade.

BROADER MARKET CONTEXT (SPY):
{json.dumps(spy_context, indent=2) if spy_context else "No market context available."}

SELECTION RULES:
1. QUANTITY: Select between 3 and 10 tickers. 
2. QUALITY OVER QUANTITY: If there are many strong setups (aligned with SPY, high relative volume, earnings), pick closer to 10. If the market is choppy or setups are weak, pick closer to 3.
3. MARKET ALIGNMENT: If SPY is in a heavy downtrend, prioritize 'Short' setups.
4. Relative Strength: Favor stocks outperforming the SPY.

You must be decisive but disciplined. Do not pick a stock just to fill a quota.
"""
        user_prompt = f"""Evaluate the following asset data and select the best candidates to trade this week.
        
Asset Data:
{json.dumps(universe_data, indent=2)}

Return your selection as a JSON object with a 'selected_tickers' list and a brief 'rationale' for each.
"""
        
        from pydantic import BaseModel
        class SelectionResponse(BaseModel):
            selected_tickers: List[str]
            rationales: Dict[str, str]

        response = self.llm_port.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=SelectionResponse
        )
        
        print(f"[{self.name}] Selected {len(response.selected_tickers)} tickers: {', '.join(response.selected_tickers)}")
        return response.selected_tickers

    def analyze(self, ticker: str, context: Dict[str, Any]) -> AgentSignal:
        raise NotImplementedError("SelectorAgent uses analyze_universe() instead of analyze().")

    def classify_shortlist(
        self,
        as_of_date: str,
        long_candidates: List[CandidateOpportunity],
        short_candidates: List[CandidateOpportunity],
        market_context: Dict[str, Any] | None = None,
    ) -> ShortlistReview:
        print(f"[{self.name}] Classifying shortlist of {len(long_candidates)} longs and {len(short_candidates)} shorts...")

        system_prompt = f"""You are the Asset Selection Agent operating as a classification and filtering layer.
You are NOT choosing trades from scratch. The ML system already shortlisted candidates.

Your job:
1. Classify every candidate into one of:
   - momentum_long
   - undervalued_recovery
   - quality_compounder
   - overvalued_fade
   - catalyst_short
   - watchlist
   - no_trade
2. Assign an expectation view:
   - undervalued
   - overvalued
   - fair
   - priced_in
3. Assign an execution recommendation:
   - promote
   - hold_for_watchlist
   - block

Rules:
- Promote only when ML ranking and contextual evidence align.
- A short candidate should be blocked if squeeze risk, takeover risk, or contradictory evidence is high.
- Watchlist medium-conviction names instead of forcing a trade.
- Respect the side proposed by ML; do not flip long candidates into shorts or vice versa.

Market context:
{json.dumps(market_context or {}, indent=2)}
"""
        user_prompt = json.dumps(
            {
                "as_of_date": as_of_date,
                "long_candidates": [candidate.model_dump() for candidate in long_candidates],
                "short_candidates": [candidate.model_dump() for candidate in short_candidates],
            },
            indent=2,
        )

        from pydantic import BaseModel

        class ReviewResponse(BaseModel):
            classifications: List[CandidateClassification]

        response = self.llm_port.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=ReviewResponse,
        )
        return ShortlistReview(
            as_of_date=as_of_date,
            long_candidates=long_candidates,
            short_candidates=short_candidates,
            classifications=response.classifications,
        )
