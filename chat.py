import os
from groq import Groq
from rich.console import Console
from rich.markdown import Markdown
from dotenv import load_dotenv
from ingest import ingest_document
from retriever import Retriever

# Load API key from .env file
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Initialize console for pretty output
console = Console()

# Conversation history for multi-turn chat
conversation_history = []


def build_prompt(question: str, context_chunks: list[str]) -> str:
    """Build RAG prompt with retrieved context."""
    context = "\n\n---\n\n".join(context_chunks)

    return f"""You are a helpful assistant that answers questions about a document.
Use ONLY the context provided below to answer. 
If the answer is not in the context, say "I couldn't find that in the document."
Do not make up information.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def chat(question: str, retriever: Retriever) -> str:
    """
    Single turn of RAG pipeline:
    1. Retrieve relevant chunks
    2. Build prompt
    3. Call LLM
    4. Return answer
    """
    # Step 1: Retrieve
    relevant_chunks = retriever.retrieve(question, top_k=3)

    # Step 2: Build prompt
    prompt = build_prompt(question, relevant_chunks)

    # Step 3: Add to conversation history
    conversation_history.append({
        "role": "user",
        "content": prompt
    })

    # Step 4: Call LLM
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=conversation_history,
        temperature=0.2,
        max_tokens=500,
        top_p=0.9
    )

    answer = response.choices[0].message.content

    # Save assistant response to history
    conversation_history.append({
        "role": "assistant",
        "content": answer
    })

    return answer


def main():
    console.print("\n[bold blue]📚 PDF RAG Chatbot[/bold blue]")
    console.print("Powered by Llama 3 + ChromaDB\n")

    # Get file path
    filepath = input("Enter path to PDF or TXT file: ").strip()

    # Ingest document
    collection = ingest_document(filepath)
    retriever = Retriever(collection)

    console.print("\n[green]✅ Document ready! Ask anything about it.[/green]")
    console.print("[dim]Type 'quit' to exit[/dim]\n")

    # Chat loop
    while True:
        question = input("You: ").strip()

        if not question:
            continue
        if question.lower() == 'quit':
            break

        answer = chat(question, retriever)
        console.print(f"\n[bold]Bot:[/bold]")
        console.print(Markdown(answer))
        print()


if __name__ == "__main__":
    main()