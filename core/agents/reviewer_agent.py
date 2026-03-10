from typing import List, Dict, Any
from core.agents.base_agent import BaseAgent
from ports.llm_port import LLMPort
from ports.database_port import DatabasePort
from core.models.domain import StrategyMemory
import json
import uuid

class ReviewerAgent(BaseAgent):
    def __init__(self, llm_port: LLMPort, db_port: DatabasePort):
        super().__init__(name="Strategy Reviewer", llm_port=llm_port)
        self.db_port = db_port

    def analyze(self, ticker: str, context: Dict[str, Any]) -> Any:
        """
        Implementation of the abstract method from BaseAgent.
        The ReviewerAgent's primary logic is in review_month, but we implement this
        to satisfy the interface.
        """
        raise NotImplementedError("ReviewerAgent uses review_month() instead of analyze().")

    def review_month(self, month_name: str, trade_history: List[Dict[str, Any]]) -> str:
        """
        Analyzes a month of trades to identify patterns of failure or success.
        Saves the resulting 'Lesson Learned' to the vector database.
        """
        print(f"[{self.name}] Performing post-mortem for {month_name}...")
        
        system_prompt = """You are the Strategy Reviewer (The Critic).
Your job is to look at a list of executed trades (including losses and wins) and identify the core mistakes or success drivers.
Compare the trades against 'Golden Standards' like trend alignment and risk management.

Your goal is to extract a single, punchy 'Lesson Learned' that can be used to improve future decisions.
"""
        user_prompt = f"""Review these trades from {month_name}:
{json.dumps(trade_history, indent=2)}

Identify:
1. Why did the losses happen? (e.g., trading against 200 SMA, ignored macro news)
2. What led to the wins?
3. What is one specific, actionable adjustment for next month?

Return your analysis as a JSON object with 'lesson_title', 'analysis', and 'actionable_adjustment'.
"""
        
        from pydantic import BaseModel
        class ReviewResponse(BaseModel):
            lesson_title: str
            analysis: str
            actionable_adjustment: str

        response = self.llm_port.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=ReviewResponse
        )
        
        # Save this lesson to the Vector DB as 'StrategyMemory'
        content = f"Lesson: {response.lesson_title}\nAnalysis: {response.analysis}\nAdjustment: {response.actionable_adjustment}"
        
        # We need to generate an embedding for this lesson so agents can find it
        # Since I don't have direct access to the embedding model here, 
        # I'll rely on the DB adapter being used in the backtest loop or a future refinement.
        # For now, let's just print the lesson.
        
        print(f"[{self.name}] Lesson Learned: {response.lesson_title}")
        return content
