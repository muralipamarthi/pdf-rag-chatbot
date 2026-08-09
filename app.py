import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from pypdf import PdfReader
from utils import chunk_text

# Load env
load_dotenv()

# Page config
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="centered"
)

# Initialize models (cached so they don't reload every time)
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    chroma_client = chromadb.Client()
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return embedding_model, chroma_client, groq_client

embedding_model, chroma_client, groq_client = load_models()


def ingest_document(file_bytes: bytes, filename: str) -> chromadb.Collection:
    """Process uploaded file and store in vector DB."""
    
    # Extract text
    if filename.endswith('.pdf'):
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as f:
            f.write(file_bytes)
            f.flush()
            reader = PdfReader(f.name)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
    else:
        text = file_bytes.decode('utf-8')

    # Chunk
    chunks = chunk_text(text, chunk_size=500, overlap=50)

    # Store in vector DB
    collection_name = filename.replace('.', '_').replace(' ', '_')
    
    # Delete if exists (for re-uploads)
    try:
        chroma_client.delete_collection(collection_name)
    except:
        pass
    
    collection = chroma_client.create_collection(collection_name)
    embeddings = embedding_model.encode(chunks).tolist()
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    return collection, len(chunks)


def retrieve(query: str, collection: chromadb.Collection, top_k: int = 3) -> list[str]:
    """Find most relevant chunks."""
    query_embedding = embedding_model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )
    return results['documents'][0]


def chat(question: str, collection: chromadb.Collection) -> str:
    """RAG pipeline: retrieve + generate."""
    
    # Retrieve relevant chunks
    chunks = retrieve(question, collection)
    context = "\n\n---\n\n".join(chunks)

    # Build prompt
    prompt = f"""You are a helpful assistant that answers questions about a document.
Use ONLY the context provided below to answer.
If the answer is not in the context, say "I couldn't find that in the document."
Do not make up information.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

    # Call LLM with full conversation history
    messages = st.session_state.messages.copy()
    messages[-1]["content"] = prompt

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.2,
        max_tokens=500,
        top_p=0.9
    )

    return response.choices[0].message.content


# ---- UI ----

st.title("📚 PDF RAG Chatbot")
st.caption("Upload a PDF or TXT file and ask questions about it!")

# Sidebar
with st.sidebar:
    st.header("📁 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF or TXT file",
        type=["pdf", "txt"]
    )

    if uploaded_file:
        with st.spinner("Processing document..."):
            collection, num_chunks = ingest_document(
                uploaded_file.read(),
                uploaded_file.name
            )
            st.session_state.collection = collection
            st.success(f"✅ Ready! Split into {num_chunks} chunks.")

    st.divider()
    st.markdown("### How it works")
    st.markdown("""
    1. 📄 Upload your document
    2. ✂️ It gets split into chunks
    3. 🔢 Chunks are embedded into vectors
    4. 🔍 Your question finds relevant chunks
    5. 🤖 Llama 3 answers using those chunks
    """)

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask something about your document..."):
    
    # Check if document is uploaded
    if "collection" not in st.session_state:
        st.warning("⚠️ Please upload a document first!")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get and show bot response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = chat(prompt, st.session_state.collection)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})