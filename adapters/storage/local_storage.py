import json
import os
from pathlib import Path
from typing import Optional
from datetime import datetime

from core.models.domain import StrategyMemory, CoordinatorDecision
from ports.storage_port import StoragePort

class LocalStorageAdapter(StoragePort):
    def __init__(self, base_path: str = "storage"):
        self.memory_path = Path(base_path) / "memory"
        self.writeup_path = Path(base_path) / "writeups"
        
        # Ensure directories exist
        self.memory_path.mkdir(parents=True, exist_ok=True)
        self.writeup_path.mkdir(parents=True, exist_ok=True)

    def save_memory(self, memory: StrategyMemory) -> None:
        file_path = self.memory_path / f"{memory.topic.lower().replace(' ', '_')}.json"
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(memory.model_dump_json(indent=4))
            
    def load_memory(self, topic: str) -> Optional[StrategyMemory]:
        file_path = self.memory_path / f"{topic.lower().replace(' ', '_')}.json"
        
        if not file_path.exists():
            return None
            
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return StrategyMemory(**data)

    def save_writeup(self, decision: CoordinatorDecision, markdown_content: str) -> None:
        date_str = decision.timestamp.strftime("%Y-%m-%d")
        safe_ticker = decision.ticker.replace("/", "_").upper()
        
        # Create a specific directory for this ticker if it doesn't exist
        ticker_dir = self.writeup_path / safe_ticker
        ticker_dir.mkdir(parents=True, exist_ok=True)
        
        # We might have multiple writeups for a ticker in a day, append a timestamp
        time_str = decision.timestamp.strftime("%H%M%S")
        filename = f"{date_str}_{time_str}.md"
        file_path = ticker_dir / filename
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"# Writeup for {decision.ticker}\n\n")
            f.write(f"**Date:** {decision.timestamp.isoformat()}\n")
            f.write(f"**Action:** {decision.recommended_action.upper()}\n")
            f.write(f"**Bias:** {decision.final_bias.capitalize()}\n\n")
            f.write("---\n\n")
            f.write(markdown_content)
