from pydantic import BaseModel, Field
from typing import List, Literal, Optional, Dict, Any
from datetime import datetime

class AgentSignal(BaseModel):
    agent_name: str
    ticker: str
    signal: Literal["bullish", "bearish", "neutral", "no-trade"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    time_horizon: Literal["intraday", "1-3 days", "1-4 weeks", "long-term"]
    recommended_action: Literal["long", "short", "watchlist", "no-trade", "reduce size"]
    source_quality: float = Field(..., ge=0.0, le=1.0)
    rationale: str
    sources: Optional[List[Dict[str, str]]] = Field(default=[], description="List of specific articles or data points cited.")
    stop_loss_price: Optional[float] = Field(default=None, description="Logical stop loss identified by the risk process.")
    suggested_position_size_usd: Optional[float] = Field(default=None, ge=0.0, description="Risk-adjusted notional size for the trade.")
    max_risk_bps: Optional[int] = Field(default=None, ge=0, description="Maximum account risk in basis points.")

class CoordinatorDecision(BaseModel):
    ticker: str
    overall_score: float = Field(..., ge=-1.0, le=1.0)
    final_bias: Literal["bullish", "bearish", "neutral"]
    time_horizon: str
    recommended_action: str
    suggested_entry_price: Optional[float] = Field(description="The exact price to enter the trade. None if no-trade.")
    suggested_position_size_usd: Optional[float] = Field(description="How many dollars of the account balance to allocate to this trade.")
    stop_loss_price: Optional[float] = Field(description="The exact price to cut losses.")
    take_profit_target: Optional[float] = Field(description="The exact price to take profits.")
    max_risk_bps: int
    contingency_plan: str
    agent_disagreement_flag: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
class StrategyMemory(BaseModel):
    id: str
    topic: str
    content: str
    tags: List[str]
    last_updated: datetime = Field(default_factory=datetime.utcnow)


class NewsEventAnnotation(BaseModel):
    ticker: str
    as_of_date: str
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    corroboration_score: float = Field(..., ge=0.0)
    source_quality_score: float = Field(..., ge=0.0)
    official_filing_count_7d: float = Field(..., ge=0.0)
    news_volume_7d: float = Field(..., ge=0.0)
    dominant_catalyst: Literal["earnings", "regulatory", "mna", "product", "macro", "none", "other"]
    contradiction_score: float = Field(..., ge=0.0, le=1.0)
    materiality_score: float = Field(..., ge=0.0, le=1.0)
    novelty_score: float = Field(..., ge=0.0, le=1.0)
    expectation_gap_score: float = Field(..., ge=-1.0, le=1.0)
    priced_in_score: float = Field(..., ge=0.0, le=1.0)
    bull_case_strength: float = Field(..., ge=0.0, le=1.0)
    bear_case_strength: float = Field(..., ge=0.0, le=1.0)
    squeeze_risk_score: float = Field(..., ge=0.0, le=1.0)
    annotation_confidence: float = Field(..., ge=0.0, le=1.0)
    raw_items: int = Field(..., ge=0)
    publisher_tier: Literal["primary", "mixed", "secondary"]
    summary: str


class CandidateOpportunity(BaseModel):
    ticker: str
    side: Literal["long", "short"]
    rank: int = Field(..., ge=1)
    score: float
    long_score: float = Field(..., ge=0.0, le=1.0)
    short_score: float = Field(..., ge=0.0, le=1.0)
    percentile: float = Field(..., ge=0.0, le=1.0)
    price_snapshot: Dict[str, Any] = Field(default_factory=dict)
    feature_snapshot: Dict[str, float] = Field(default_factory=dict)
    annotation_summary: Optional[Dict[str, Any]] = None


class CandidateClassification(BaseModel):
    ticker: str
    side: Literal["long", "short"]
    classification: Literal[
        "momentum_long",
        "undervalued_recovery",
        "quality_compounder",
        "overvalued_fade",
        "catalyst_short",
        "watchlist",
        "no_trade",
    ]
    expectation_view: Literal["undervalued", "overvalued", "fair", "priced_in"]
    execution_recommendation: Literal["promote", "hold_for_watchlist", "block"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    thesis_summary: str
    supporting_catalysts: List[str] = Field(default_factory=list)
    disconfirming_factors: List[str] = Field(default_factory=list)
    risk_flags: List[str] = Field(default_factory=list)


class ShortlistReview(BaseModel):
    as_of_date: str
    long_candidates: List[CandidateOpportunity]
    short_candidates: List[CandidateOpportunity]
    classifications: List[CandidateClassification]
