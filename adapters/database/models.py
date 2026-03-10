from sqlalchemy import Column, String, Float, DateTime, Text, JSON
from sqlalchemy.orm import declarative_base
from pgvector.sqlalchemy import Vector
from datetime import datetime

Base = declarative_base()

class KnowledgeEmbedding(Base):
    __tablename__ = 'knowledge_embeddings'
    
    id = Column(String, primary_key=True)
    content = Column(Text, nullable=False)
    metadata_json = Column(JSON, default={})
    # Using 768 dimensions for Gemini embeddings, adjust if using different model
    embedding = Column(Vector(768)) 
    created_at = Column(DateTime, default=datetime.utcnow)

class TradeRecord(Base):
    __tablename__ = 'trade_records'
    
    id = Column(String, primary_key=True)
    ticker = Column(String, nullable=False)
    action = Column(String, nullable=False) # long, short
    size = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    rationale = Column(Text)
    timestamp = Column(DateTime, default=datetime.utcnow)
