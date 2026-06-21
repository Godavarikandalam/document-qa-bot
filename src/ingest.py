import os
import json
import faiss
import numpy as np
from pypdf import PdfReader
from docx import Document
from tqdm import tqdm
from google import genai
from dotenv import load_dotenv
from src.config import GEMINI_API_KEY, DATA_PATH, CHUNK_SIZE, CHUNK_OVERLAP, DB_PATH

load_dotenv()
client_genai = genai.Client(api_key=GEMINI_API_KEY)


def get_embedding(text):
    r = client_genai.models.embed_content(
        model="gemini-embedding-001", contents=text)
    return [float(x) for x in r.embeddings[0].values]


def load_documents():
    all_chunks = []
    for file_name in os.listdir(DATA_PATH):
        file_path = os.path.join(DATA_PATH, file_name)
        if file_name.endswith(".pdf"):
            reader = PdfReader(file_path)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    text = " ".join(text.split())
                    start = 0
                    while start < len(text):
                        end = min(start + CHUNK_SIZE, len(text))
                        all_chunks.append({
                            "text": text[start:end],
                            "source": file_name,
                            "page": i + 1
                        })
                        start += (CHUNK_SIZE - CHUNK_OVERLAP)
        elif file_name.endswith(".docx"):
            doc = Document(file_path)
            text = "\n".join(
                [p.text for p in doc.paragraphs if p.text.strip()])
            if text:
                start = 0
                while start < len(text):
                    end = min(start + CHUNK_SIZE, len(text))
                    all_chunks.append({
                        "text": text[start:end],
                        "source": file_name,
                        "page": 1
                    })
                    start += (CHUNK_SIZE - CHUNK_OVERLAP)
        print(f"  Loaded: {file_name}")
    return all_chunks


def main():
    print("📂 Loading documents...")
    all_chunks = load_documents()
    print(f"✂️  Total chunks: {len(all_chunks)}")

    print("\n🔢 Generating embeddings...")
    embeddings = []
    for chunk in tqdm(all_chunks):
        emb = get_embedding(chunk["text"])
        embeddings.append(emb)

    print("\n💾 Saving to FAISS index...")
    dim = len(embeddings[0])
    index = faiss.IndexFlatIP(dim)
    vectors = np.array(embeddings, dtype=np.float32)
    faiss.normalize_L2(vectors)
    index.add(vectors)

    os.makedirs(DB_PATH, exist_ok=True)
    faiss.write_index(index, os.path.join(DB_PATH, "faiss_index.bin"))

    with open(os.path.join(DB_PATH, "metadata.json"), "w") as f:
        json.dump(all_chunks, f)

    print(f"✅ Successfully indexed {len(all_chunks)} chunks!")


if __name__ == "__main__":
    main()
