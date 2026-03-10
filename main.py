import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from fastapi import FastAPI
from adapters.storage.local_storage import LocalStorageAdapter
from core.models.domain import StrategyMemory
import uvicorn

app = FastAPI(title="Investire AI System", description="Hexagonal Multi-Agent Trading Architecture")

# Initialize Adapters
storage_adapter = LocalStorageAdapter()

@app.get("/")
def read_root():
    return {"status": "online", "architecture": "hexagonal"}

@app.post("/test-storage")
def test_storage():
    """Endpoint to test the storage port and adapter mapping."""
    test_memory = StrategyMemory(
        id="test-1",
        topic="Market Regime",
        content="The current market regime is highly volatile. The AI should prioritize the options and risk agents.",
        tags=["regime", "volatility", "meta-strategy"]
    )
    
    storage_adapter.save_memory(test_memory)
    return {"message": "Memory saved successfully to storage/memory/market_regime.json"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
