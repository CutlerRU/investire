from typing import Dict, Any
from abc import ABC, abstractmethod
from core.models.domain import AgentSignal

class BaseAgent(ABC):
    """Core domain logic for an agent. Notice it takes an LLMPort in the constructor."""
    def __init__(self, name: str, llm_port):
        self.name = name
        self.llm_port = llm_port
        
    @abstractmethod
    def analyze(self, ticker: str, context: Dict[str, Any]) -> AgentSignal:
        pass
