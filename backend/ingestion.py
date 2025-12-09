# ingestion.py (FULL FREE VERSION)

import os
import glob
import pdfplumber
import re
from pymongo import MongoClient
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


load_dotenv()

MONGO_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("MONGO_DB", "college_bot")
COLLECTION = os.getenv("MONGO_COLLECTION", "rag_chunks")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Connect to MongoDB
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
col = db[COLLECTION]

# FREE embedding model
embed_model = SentenceTransformer(EMBED_MODEL)

# Chunk sizes
CHUNK_SIZE = 300  # number of words per chunk
CHUNK_OVERLAP = 50  # overlapping words for smoother context


def extract_text_from_pdf(path):
    """Extract text from a PDF file."""
    text = ""
    with pdfplumber.open(path) as pdf:
        for p in pdf.pages:
            page_text = p.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def clean_text(t):
    """Clean unwanted extra spaces and newlines."""
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def chunk_text_words(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word chunks."""
    words = text.split()
    chunks = []
    index = 0

    while index < len(words):
        chunk = words[index : index + size]
        chunks.append(" ".join(chunk))
        index += size - overlap

    return chunks


def ingest_folder(folder="data"):
    """Ingest all files from the data folder into MongoDB."""
    files = glob.glob(os.path.join(folder, "*"))

    for f in files:
        filename = os.path.basename(f)

        # Extract text based on file type
        if f.lower().endswith(".pdf"):
            text = extract_text_from_pdf(f)
        else:
            with open(f, "r", encoding="utf-8") as fh:
                text = fh.read()

        text = clean_text(text)

        # Create chunks
        chunks = chunk_text_words(text)

        # FREE embeddings from SentenceTransformer
        embeddings = embed_model.encode(chunks, show_progress_bar=True)

        # Insert into MongoDB
        for chunk, emb in zip(chunks, embeddings):
            document = {
                "chunk": chunk,
                "embedding": emb.tolist(),
                "source": filename,
            }
            col.insert_one(document)

        print(f"Ingested {len(chunks)} chunks from {filename}")


if __name__ == "__main__":
    ingest_folder("data")
