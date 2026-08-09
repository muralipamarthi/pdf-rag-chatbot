# PDF RAG Chatbot 🤖

Ask questions about any PDF or text document using Retrieval-Augmented Generation (RAG).

## Architecture

Document → Chunking → Embeddings → ChromaDB
↓
User Question → Embed → Retrieve Top-K Chunks
↓
Chunks + Question → Llama 3 → Answer

## Tech Stack
- **LLM:** Llama 3 8B via Groq API
- **Embeddings:** all-MiniLM-L6-v2 (Sentence Transformers)
- **Vector Store:** ChromaDB (local)
- **Chunking:** 500-token chunks with 50-token overlap

## Key Design Decisions
- **Chunk overlap:** Prevents context loss at boundaries
- **Temperature=0.2:** Keeps answers factual, reduces hallucination
- **Top-k=3:** Balances context richness vs prompt length
- **RAG over fine-tuning:** No model retraining needed when docs change

## Setup
```bash
pip install -r requirements.txt
python chat.py
```

## How to Use
1. Run `python chat.py`
2. Enter path to your PDF or TXT file
3. Ask questions about the document!

## Limitations
- Very large PDFs may be slow to ingest
- Scanned PDFs (image-based) not supported
- LLM may still hallucinate despite low temperature