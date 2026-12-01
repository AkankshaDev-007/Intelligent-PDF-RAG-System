
from sentence_transformers import SentenceTransformer
import numpy as np


MODEL_NAME = "BAAI/bge-base-en-v1.5"
QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


class EmbeddingModel:
    """
    Generate normalized vector embeddings for document chunks
    and user queries.
    """

    def __init__(self, model_name=MODEL_NAME):
        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        # BGE model maximum input length
        self.model.max_seq_length = 512

        print("Embedding model loaded successfully.")

    def embed_documents(self, chunks):
        """
        Generate embeddings for document chunks.
        """

        if not chunks:
            return []

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embedded_chunks = []

        for chunk, embedding in zip(chunks, embeddings):

            chunk_data = chunk.copy()

            # Convert NumPy vector into a Python list
            chunk_data["embedding"] = embedding.tolist()

            embedded_chunks.append(chunk_data)

        return embedded_chunks

    def embed_query(self, query):
        """
        Generate an embedding for a user's question.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        formatted_query = QUERY_INSTRUCTION + query.strip()

        embedding = self.model.encode(
            formatted_query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding.tolist()
