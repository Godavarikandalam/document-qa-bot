import os
import json
import faiss
import numpy as np
from pypdf import PdfReader
from tqdm import tqdm
from google import genai
from dotenv import load_dotenv

load_dotenv()
client_genai = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))


def get_embedding(text):
    r = client_genai.models.embed_content(
        model="gemini-embedding-001", contents=text)
    return [float(x) for x in r.embeddings[0].values]


# Load documents
print("Loading documents...")
all_chunks = []
data_path = "./data"
for file_name in os.listdir(data_path):
    file_path = os.path.join(data_path, file_name)
    if file_name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                text = " ".join(text.split())
                # chunk it
                start = 0
                while start < len(text):
                    end = min(start + 1000, len(text))
                    all_chunks.append({
                        "text": text[start:end],
                        "source": file_name,
                        "page": i + 1
                    })
                    start += 800
    print(f"  Loaded: {file_name}")

print(f"Total chunks: {len(all_chunks)}")

# Generate embeddings
print("\nGenerating embeddings...")
embeddings = []
for i, chunk in enumerate(tqdm(all_chunks)):
    emb = get_embedding(chunk["text"])
    embeddings.append(emb)

# Save to FAISS
print("\nSaving to FAISS index...")
dim = len(embeddings[0])
index = faiss.IndexFlatIP(dim)
vectors = np.array(embeddings, dtype=np.float32)
faiss.normalize_L2(vectors)
index.add(vectors)

os.makedirs("./db", exist_ok=True)
faiss.write_index(index, "./db/faiss_index.bin")

# Save metadata
with open("./db/metadata.json", "w") as f:
    json.dump(all_chunks, f)

print(f"✅ Successfully saved {len(all_chunks)} chunks to FAISS!")
