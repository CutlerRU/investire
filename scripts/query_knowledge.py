import sys
import os
from pathlib import Path
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent.parent))
load_dotenv()

from adapters.database.postgres_adapter import PostgresAdapter
from litellm import embedding

db = PostgresAdapter()
EMBEDDING_MODEL = os.getenv("LITELLM_EMBEDDING_MODEL", "vertex_ai/text-embedding-004")

try:
    print("Generating query embedding...")
    emb_response = embedding(
        model=EMBEDDING_MODEL,
        input=["What are the specific rules for setting a stop loss?"],
        vertex_location="global" 
    )
    vector = emb_response.data[0]["embedding"]
    
    print("Searching database...")
    results = db.search_knowledge(vector, limit=3)
    print("\n--- TOP 3 EXTRACTED PRINCIPLES ---\n")
    for r in results:
        print(f"[{r['metadata'].get('book', 'Unknown')}]")
        print(r["content"])
        print("-" * 60)
except Exception as e:
    print(f"Error: {e}")
