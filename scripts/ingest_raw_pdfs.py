import asyncio
import os
import base64
from pathlib import Path
from litellm import acompletion, aembedding
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv
import uuid
import json
import sys

sys.path.append(str(Path(__file__).parent.parent))
load_dotenv()

from adapters.database.postgres_adapter import PostgresAdapter

db_adapter = PostgresAdapter()

class ExtractedPrinciple(BaseModel):
    category: str = Field(description="E.g., 'Risk Management', 'Technical Setup', 'Psychology', 'Macro', 'Fundamental'")
    principle: str = Field(description="The core investing rule or insight.")
    rationale: str = Field(description="Why this principle works, according to the text.")

class IngestionResult(BaseModel):
    principles: List[ExtractedPrinciple]

LITELLM_MODEL = os.getenv("LITELLM_MODEL", "vertex_ai/gemini-3.1-pro-preview")
EMBEDDING_MODEL = os.getenv("LITELLM_EMBEDDING_MODEL", "vertex_ai/text-embedding-004")
LOCATION = os.getenv("VERTEX_LOCATION", "global")

FAILED_PDFS = [
    "storage/literature/The New Market Wizards.pdf",
    "storage/literature/Technical Analysis of the Financial Markets.pdf"
]

async def process_raw_pdf(pdf_path_str: str):
    pdf_path = Path(pdf_path_str)
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        return

    print(f"\n======================================")
    print(f"Reading {pdf_path.name} as raw bytes...")
    
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
        
    pdf_base64 = base64.b64encode(pdf_bytes).decode("utf-8")
    
    system_prompt = (
        "You are an expert financial analyst and 'Ingestion Agent' for an AI trading system.\n"
        "Your job is to read the provided golden-standard investing book and extract concrete, actionable principles.\n"
        "Focus on: Technical setups, Risk Management rules, Trading Psychology, Fundamental metrics, and Macro analysis.\n"
        "Ignore introductory filler and generic stories. Extract as many distinct rules as you can find across the entire text."
    )
    
    schema = IngestionResult.model_json_schema()
    system_prompt += f"\n\nYou MUST return ONLY valid JSON matching this schema:\n{json.dumps(schema, indent=2)}"
    
    print(f"Sending {pdf_path.name} to Gemini (Size: {len(pdf_bytes)/1024/1024:.2f} MB)...")
    print(f"This may take a minute depending on the document size.")
    
    try:
        response = await acompletion(
            model=LITELLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user", 
                    "content": [
                        {"type": "text", "text": f"Book: {pdf_path.name}\n\nPlease analyze this entire PDF document and extract the core trading principles."},
                        {"type": "image_url", "image_url": {"url": f"data:application/pdf;base64,{pdf_base64}"}}
                    ]
                }
            ],
            response_format={"type": "json_object"},
            vertex_location=LOCATION,
            timeout=300 # Give it 5 minutes to process a whole book
        )
        
        content = response.choices[0].message.content
        result_data = json.loads(content)
        result = IngestionResult(**result_data)
        
        if not result.principles:
            print(f"[{pdf_path.name}] No principles extracted.")
            return
            
        print(f"[{pdf_path.name}] Yielded {len(result.principles)} principles. Generating embeddings...")
        
        for i, p in enumerate(result.principles):
            embed_text = f"Category: {p.category}\nPrinciple: {p.principle}\nRationale: {p.rationale}"
            
            emb_response = await aembedding(
                model=EMBEDDING_MODEL,
                input=[embed_text],
                vertex_location=LOCATION
            )
            
            embedding_vector = emb_response.data[0]['embedding']
            chunk_id = str(uuid.uuid4())
            
            metadata = {
                "book": pdf_path.name,
                "category": p.category,
                "chunk_index": "full_doc_raw",
                "principle_index": i
            }
            
            db_adapter.save_knowledge(
                chunk_id=chunk_id,
                content=embed_text,
                embedding=embedding_vector,
                metadata=metadata
            )
            
        print(f"[{pdf_path.name}] Successfully saved {len(result.principles)} principles to database.")

    except Exception as e:
        print(f"[{pdf_path.name}] Error processing document: {e}")

async def main():
    for pdf_file in FAILED_PDFS:
        await process_raw_pdf(pdf_file)

if __name__ == "__main__":
    asyncio.run(main())
