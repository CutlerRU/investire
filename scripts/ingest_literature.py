import asyncio
import os
import glob
from pathlib import Path
from pypdf import PdfReader
from litellm import acompletion, aembedding
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv
import uuid
import json

# Ensure environment is loaded and adapters are accessible
import sys
sys.path.append(str(Path(__file__).parent.parent))

load_dotenv()

from adapters.database.postgres_adapter import PostgresAdapter

# Database Adapter
db_adapter = PostgresAdapter()

class ExtractedPrinciple(BaseModel):
    category: str = Field(description="E.g., 'Risk Management', 'Technical Setup', 'Psychology', 'Macro', 'Fundamental'")
    principle: str = Field(description="The core investing rule or insight.")
    rationale: str = Field(description="Why this principle works, according to the text.")

class IngestionResult(BaseModel):
    principles: List[ExtractedPrinciple]

# Configuration
LITELLM_MODEL = os.getenv("LITELLM_MODEL", "vertex_ai/gemini-2.5-pro")
EMBEDDING_MODEL = os.getenv("LITELLM_EMBEDDING_MODEL", "vertex_ai/text-embedding-004")
CHUNK_SIZE_CHARS = 40000 # ~10k tokens, easily fits in most models while preserving book context
LITERATURE_DIR = Path("storage/literature")

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Reads all text from a PDF file."""
    print(f"Reading {pdf_path.name}...")
    text = ""
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            try:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
            except Exception as page_e:
                print(f"  Warning: Could not read a page in {pdf_path.name}: {page_e}")
                continue
    except Exception as e:
        print(f"ERROR: Could not parse {pdf_path.name}. File may be corrupted or malformed. Skipping. Error: {e}")
        return ""
        
    if not text.strip():
        print(f"WARNING: {pdf_path.name} was read but no text was found (it might be an image-only scan).")
        
    return text

def chunk_text(text: str, chunk_size: int) -> List[str]:
    """Splits text into chunks of a given character length."""
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

async def process_chunk(book_name: str, chunk_index: int, total_chunks: int, text_chunk: str):
    """An 'Ingestion Agent' task that reads a chunk and extracts investing principles."""
    print(f"[{book_name}] Agent processing chunk {chunk_index}/{total_chunks}...")
    
    system_prompt = (
        "You are an expert financial analyst and 'Ingestion Agent' for an AI trading system.\n"
        "Your job is to read the provided excerpt from a golden-standard investing book and extract concrete, actionable principles.\n"
        "Focus on: Technical setups, Risk Management rules, Trading Psychology, Fundamental metrics, and Macro analysis.\n"
        "Ignore introductory filler, table of contents, and generic stories unless they contain a specific trading lesson."
    )
    
    user_prompt = f"Book: {book_name}\n\nExcerpt:\n{text_chunk}"
    
    # Define JSON schema for structured output
    schema = IngestionResult.model_json_schema()
    system_prompt += f"\n\nYou MUST return ONLY valid JSON matching this schema:\n{json.dumps(schema, indent=2)}"
    
    try:
        response = await acompletion(
            model=LITELLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            vertex_location=os.getenv("VERTEX_LOCATION", "us-central1")
        )
        
        content = response.choices[0].message.content
        result_data = json.loads(content)
        result = IngestionResult(**result_data)
        
        # Save to database
        if not result.principles:
            return
            
        print(f"[{book_name}] Chunk {chunk_index} yielded {len(result.principles)} principles. Generating embeddings...")
        
        for p in result.principles:
            # Create a string representation to embed
            embed_text = f"Category: {p.category}\nPrinciple: {p.principle}\nRationale: {p.rationale}"
            
            emb_response = await aembedding(
                model=EMBEDDING_MODEL,
                input=[embed_text],
                vertex_location=os.getenv("VERTEX_LOCATION", "us-central1")
            )
            
            embedding_vector = emb_response.data[0]['embedding']
            chunk_id = str(uuid.uuid4())
            
            metadata = {
                "book": book_name,
                "category": p.category,
                "chunk_index": chunk_index
            }
            
            db_adapter.save_knowledge(
                chunk_id=chunk_id,
                content=embed_text,
                embedding=embedding_vector,
                metadata=metadata
            )
            
        print(f"[{book_name}] Chunk {chunk_index} saved to database.")

    except Exception as e:
        print(f"[{book_name}] Error processing chunk {chunk_index}: {e}")


async def process_book(pdf_path: Path):
    """Orchestrates the reading and chunking of a single book."""
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text, CHUNK_SIZE_CHARS)
    total_chunks = len(chunks)
    
    print(f"[{pdf_path.name}] Broken into {total_chunks} chunks.")
    
    # We run the chunks in parallel, but limit concurrency so we don't hit API rate limits immediately
    semaphore = asyncio.Semaphore(5) # 5 concurrent agent calls per book
    
    async def bound_process_chunk(chunk_idx, text_chunk):
        async with semaphore:
            await process_chunk(pdf_path.name, chunk_idx, total_chunks, text_chunk)
            
    tasks = [bound_process_chunk(i+1, chunk) for i, chunk in enumerate(chunks)]
    await asyncio.gather(*tasks)
    print(f"[{pdf_path.name}] Ingestion complete.")

async def main():
    pdfs = list(LITERATURE_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {LITERATURE_DIR}")
        return
        
    print(f"Found {len(pdfs)} books to ingest. Spawning book-level agents...")
    
    # We could process books in parallel too, but it's safer to do sequentially at the book level,
    # and parallel at the chunk level to respect API rate limits.
    for pdf in pdfs:
        await process_book(pdf)
        
    print("All literature successfully ingested into the knowledge base!")

if __name__ == "__main__":
    asyncio.run(main())
