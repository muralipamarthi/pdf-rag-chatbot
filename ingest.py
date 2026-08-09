import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from utils import chunk_text

# Initialize embedding model and vector DB
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.Client()


def load_pdf(filepath: str) -> str:
    """Extract text from PDF file."""
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def load_txt(filepath: str) -> str:
    """Extract text from TXT file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


def ingest_document(filepath: str) -> chromadb.Collection:
    """
    Full ingestion pipeline:
    1. Load document
    2. Chunk text
    3. Embed chunks
    4. Store in vector DB
    """
    # Step 1: Load
    print(f"📄 Loading document: {filepath}")
    if filepath.endswith('.pdf'):
        text = load_pdf(filepath)
    elif filepath.endswith('.txt'):
        text = load_txt(filepath)
    else:
        raise ValueError("Only PDF and TXT files supported")

    # Step 2: Chunk
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    print(f"✂️  Split into {len(chunks)} chunks")

    # Step 3 & 4: Embed + Store
    collection_name = os.path.basename(filepath).replace('.', '_')
    collection = chroma_client.get_or_create_collection(collection_name)

    embeddings = embedding_model.encode(chunks).tolist()

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    print(f"✅ Stored {len(chunks)} chunks in vector store")
    return collection