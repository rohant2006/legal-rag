"""
rag.py — The RAG (Retrieval-Augmented Generation) pipeline.

This module orchestrates the full question-answering flow:
1. Take the user's question
2. Search the FAISS vector store for relevant document chunks
3. Format the retrieved chunks as context
4. Pass the question + context to the LLM
5. Return the answer along with source references
"""

from backend.embeddings import search_similar
from backend.llm import generate_answer


def ask_question(question: str) -> dict:
    """
    Full RAG pipeline: retrieve relevant chunks → generate answer.

    This is the main entry point for answering user questions.

    Args:
        question: The user's legal question as a string.

    Returns:
        A dictionary with:
          - "answer": The LLM-generated answer string
          - "sources": List of source chunks used, each with:
              - "text": The chunk text
              - "source": The filename it came from
              - "page": The page number
          - "num_sources": How many chunks were retrieved

    Raises:
        ValueError: If no documents have been uploaded yet.
    """
    print(f"\n{'='*60}")
    print(f"  Question: {question}")
    print(f"{'='*60}")

    # ─── Step 1: Retrieve relevant chunks from FAISS ───
    print("\n  Step 1: Searching for relevant document chunks...")
    relevant_docs = search_similar(question)

    if not relevant_docs:
        return {
            "answer": (
                "📄 No documents have been uploaded yet. "
                "Please upload a legal PDF document first, "
                "then ask your question."
            ),
            "sources": [],
            "num_sources": 0,
        }

    # ─── Step 2: Format chunks for the LLM prompt ───
    print("  Step 2: Formatting context for LLM...")
    context_chunks = []
    for doc in relevant_docs:
        context_chunks.append({
            "text": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "?"),
        })

    # ─── Step 3: Generate answer using LLM ───
    print("  Step 3: Generating answer with LLM...")
    answer = generate_answer(question, context_chunks)

    # ─── Step 4: Package and return the response ───
    result = {
        "answer": answer,
        "sources": context_chunks,
        "num_sources": len(context_chunks),
    }

    print(f"\n  ✓ Answer generated ({len(answer)} chars) with {len(context_chunks)} sources")
    return result
