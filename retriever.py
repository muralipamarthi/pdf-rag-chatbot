from sentence_transformers import SentenceTransformer
import chromadb

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')


class Retriever:
    """Handles semantic search over the vector store."""

    def __init__(self, collection: chromadb.Collection):
        self.collection = collection

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """
        Find most relevant chunks for a query.
        Uses cosine similarity between query and chunk embeddings.
        """
        query_embedding = embedding_model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k
        )

        return results['documents'][0]