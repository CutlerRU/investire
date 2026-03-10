from typing import List, Dict, Any
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from ports.database_port import DatabasePort
from adapters.database.models import Base, KnowledgeEmbedding, TradeRecord
import os

class PostgresAdapter(DatabasePort):
    def __init__(self, connection_string: str = None):
        if not connection_string:
            user = os.getenv("POSTGRES_USER", "investire_user")
            password = os.getenv("POSTGRES_PASSWORD", "investire_password")
            host = os.getenv("POSTGRES_HOST", "localhost")
            port = os.getenv("POSTGRES_PORT", "5432")
            db = os.getenv("POSTGRES_DB", "investire_db")
            # Using psycopg2 driver
            connection_string = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
            
        self.engine = create_engine(connection_string, echo=False)
        
        # Ensure pgvector extension exists
        with self.engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
            
        # Create all tables (does nothing if they already exist)
        Base.metadata.create_all(self.engine)
        
        # Create a session factory
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

    def save_knowledge(self, chunk_id: str, content: str, embedding: List[float], metadata: Dict[str, Any]) -> None:
        """Upsert a knowledge chunk with its vector embedding."""
        with self.SessionLocal() as session:
            record = KnowledgeEmbedding(
                id=chunk_id,
                content=content,
                metadata_json=metadata,
                embedding=embedding
            )
            session.merge(record) # Merge acts as an upsert (insert or update)
            session.commit()

    def search_knowledge(self, query_embedding: List[float], limit: int = 5) -> List[Dict[str, Any]]:
        """Search for relevant knowledge chunks using vector cosine similarity."""
        with self.SessionLocal() as session:
            # using <=> operator for cosine distance provided by pgvector
            results = session.query(KnowledgeEmbedding).order_by(
                KnowledgeEmbedding.embedding.cosine_distance(query_embedding)
            ).limit(limit).all()
            
            return [
                {
                    "id": r.id,
                    "content": r.content,
                    "metadata": r.metadata_json
                }
                for r in results
            ]
            
    def record_trade(self, trade_id: str, ticker: str, action: str, size: float, price: float, rationale: str) -> None:
        """Insert a new trade record."""
        with self.SessionLocal() as session:
            trade = TradeRecord(
                id=trade_id,
                ticker=ticker,
                action=action,
                size=size,
                price=price,
                rationale=rationale
            )
            session.add(trade)
            session.commit()
