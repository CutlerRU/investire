from abc import ABC, abstractmethod
from typing import List, Optional
from core.models.domain import StrategyMemory, CoordinatorDecision

class StoragePort(ABC):
    @abstractmethod
    def save_memory(self, memory: StrategyMemory) -> None:
        """Saves a strategy memory block (e.g., to JSON/MD)."""
        pass
        
    @abstractmethod
    def load_memory(self, topic: str) -> Optional[StrategyMemory]:
        """Loads a specific memory block by topic."""
        pass
        
    @abstractmethod
    def save_writeup(self, decision: CoordinatorDecision, markdown_content: str) -> None:
        """Saves a daily writeup to the file system."""
        pass
