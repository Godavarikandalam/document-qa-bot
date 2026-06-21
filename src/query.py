import os
import json
import faiss
import numpy as np
from google import genai
from dotenv import load_dotenv
from src.config import GEMINI_API_KEY, DB_PATH, GENERATION_MODEL, TOP_K_RESULTS

load_dotenv()
client_genai = genai.Client(api_key=GEMINI_API_KEY)


def get_embedding(text):
    r = client_genai.models.embed_content(
        model="gemini-embedding-001", contents=text)
    return [float(x) for x in r.embeddings[0].values]


def query_rag_pipeline(user_query: str) -> dict:
    # Load FAISS index and metadata
    index = faiss.read_index(os.path.join(DB_PATH, "faiss_index.bin"))
    with open(os.path.join(DB_PATH, "metadata.json"), "r") as f:
        metadata = json.load(f)

    # Embed the query
    query_emb = np.array([get_embedding(user_query)], dtype=np.float32)
    faiss.normalize_L2(query_emb)

    # Search top k results
    scores, indices = index.search(query_emb, TOP_K_RESULTS)

    # Build context
    context_blocks = []
    citations = []
    for idx in indices[0]:
        if idx == -1:
            continue
        chunk = metadata[idx]
        citation_str = f"Source: {chunk['source']}, Page: {chunk['page']}"
        context_blocks.append(f"[{citation_str}]\nContext: {chunk['text']}")
        citations.append(citation_str)

    context_payload = "\n\n---\n\n".join(context_blocks)

    prompt = (
        "You are a helpful document Q&A assistant. "
        "Below are excerpts from documents. Read them carefully and answer the question based on what you find.\n\n"
        f"DOCUMENT EXCERPTS:\n{context_payload}\n\n"
        f"QUESTION: {user_query}\n\n"
        "Answer based on the excerpts above. Be specific and detailed. "
        "Mention which document and page you got the information from.\n\n"
        "ANSWER:"
    )
    response = client_genai.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return {
        "answer": response.text,
        "citations": citations,
        "raw_context": [metadata[i]["text"] for i in indices[0] if i != -1]
    }
