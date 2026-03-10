from abc import ABC, abstractmethod
from typing import List, Dict, Any

class DatabasePort(ABC):
    @abstractmethod
    def save_knowledge(self, chunk_id: str, content: str, embedding: List[float], metadata: Dict[str, Any]) -> None:
        """Saves a chunk of knowledge with its vector embedding."""
        pass
        
    @abstractmethod
    def search_knowledge(self, query_embedding: List[float], limit: int = 5) -> List[Dict[str, Any]]:
        """Searches for relevant knowledge chunks using vector similarity."""
        pass
        
    @abstractmethod
    def record_trade(self, trade_id: str, ticker: str, action: str, size: float, price: float, rationale: str) -> None:
        """Records an executed or paper trade."""
        pass
