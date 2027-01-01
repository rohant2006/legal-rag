"""
ingest.py — Step 1 of the RAG pipeline.

Reads all PDFs (and optional JSON files) from the ./data folder,
splits them into section-level chunks, embeds them with a free local
model, and stores them in a persistent ChromaDB vector database.

Run:  python ingest.py
"""

import json
import re
from pathlib import Path

import chromadb
import pdfplumber

DATA_DIR = Path("data")          # put your PDFs / JSON files here
DB_DIR = "chroma_db"             # vector DB is saved here
COLLECTION_NAME = "legal_sections"

# Matches headings like: "Section 302.", "Sec. 420 —", "302. Punishment for..."
SECTION_PATTERN = re.compile(
    r"(?=\n\s*(?:Section|Sec\.?|SECTION)?\s*\d{1,4}[A-Z]?\s*[\.\-–—:]\s+[A-Z])"
)

MAX_CHARS = 2500   # fallback chunk size if a section is huge / no sections found
OVERLAP = 250


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract all text from a PDF file."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
    return "\n".join(pages)


def split_into_sections(text: str) -> list[str]:
    """Split legal text at section boundaries; fall back to size-based chunks."""
    parts = [p.strip() for p in SECTION_PATTERN.split(text) if p.strip()]

    # If the regex found real structure, keep it; otherwise size-based split
    if len(parts) < 3:
        parts = [text]

    chunks = []
    for part in parts:
        if len(part) <= MAX_CHARS:
            chunks.append(part)
        else:
            # split oversized sections with overlap so nothing is lost
            start = 0
            while start < len(part):
                chunks.append(part[start : start + MAX_CHARS])
                start += MAX_CHARS - OVERLAP
    return [c for c in chunks if len(c) > 50]  # drop tiny fragments


def load_json_records(json_path: Path) -> list[dict]:
    """
    Supports JSON like:
      [{"section": "302", "title": "...", "description": "..."} , ...]
    Any dict is flattened to text.
    """
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    records = data if isinstance(data, list) else [data]
    out = []
    for rec in records:
        if isinstance(rec, dict):
            text = "\n".join(f"{k}: {v}" for k, v in rec.items())
        else:
            text = str(rec)
        out.append({"text": text})
    return out


def guess_section_id(chunk: str) -> str:
    m = re.search(r"(?:Section|Sec\.?)?\s*(\d{1,4}[A-Z]?)", chunk[:120])
    return m.group(1) if m else "unknown"


def main():
    client = chromadb.PersistentClient(path=DB_DIR)
    # Fresh rebuild each run so re-ingesting doesn't duplicate
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    doc_id = 0
    files = list(DATA_DIR.glob("*.pdf")) + list(DATA_DIR.glob("*.json"))
    if not files:
        print(f"No PDF/JSON files found in ./{DATA_DIR}. Add files and re-run.")
        return

    for path in files:
        print(f"Processing {path.name} ...")
        if path.suffix.lower() == ".pdf":
            text = extract_pdf_text(path)
            chunks = split_into_sections(text)
        else:
            chunks = [r["text"] for r in load_json_records(path)]

        ids, docs, metas = [], [], []
        for chunk in chunks:
            ids.append(f"doc_{doc_id}")
            docs.append(chunk)
            metas.append({
                "source": path.name,
                "section": guess_section_id(chunk),
            })
            doc_id += 1

        # Chroma embeds automatically with its default local model
        # (all-MiniLM-L6-v2 via sentence-transformers) — free, no API key.
        for i in range(0, len(docs), 100):  # batch inserts
            collection.add(
                ids=ids[i:i+100],
                documents=docs[i:i+100],
                metadatas=metas[i:i+100],
            )
        print(f"  → added {len(docs)} chunks")

    print(f"\nDone. {doc_id} total chunks stored in ./{DB_DIR}")


if __name__ == "__main__":
    main()
