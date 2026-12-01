
class Retriever:
    """
    Retrieve relevant document chunks from ChromaDB.
    """

    def __init__(self, vector_store, embedding_model):
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve(
        self,
        query,
        top_k=5,
        document_name=None
    ):
        """
        Retrieve the most relevant chunks for a question.
        """

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        # Generate question embedding
        query_embedding = (
            self.embedding_model.embed_query(query)
        )

        # Prepare optional document filter
        where_filter = None

        if document_name:
            where_filter = {
                "document_name": document_name
            }

        # Search ChromaDB
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved_chunks = []

        # Extract search results
        for i in range(len(results["ids"][0])):

            distance = results["distances"][0][i]

            # Convert cosine distance to similarity
            similarity = 1.0 - distance

            chunk = {
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "similarity": similarity
            }

            retrieved_chunks.append(chunk)

        return retrieved_chunks
