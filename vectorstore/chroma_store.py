
import chromadb
from pathlib import Path


class ChromaVectorStore:
    """
    Manage persistent storage and retrieval
    of document embeddings using ChromaDB.
    """

    def __init__(
        self,
        persist_directory="data/chroma_db",
        collection_name="pdf_documents"
    ):

        # Create database directory if it doesn't exist
        Path(persist_directory).mkdir(
            parents=True,
            exist_ok=True
        )

        # Initialize persistent ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        # Create or access the collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        print("ChromaDB initialized successfully.")

    def add_chunks(self, embedded_chunks):
        """
        Store document chunks, embeddings and metadata.
        """

        if not embedded_chunks:
            return

        ids = [
            chunk["chunk_id"]
            for chunk in embedded_chunks
        ]

        documents = [
            chunk["text"]
            for chunk in embedded_chunks
        ]

        embeddings = [
            chunk["embedding"]
            for chunk in embedded_chunks
        ]

        metadatas = [
            {
                "document_name": chunk["document_name"],
                "page_number": chunk["page_number"],
                "token_count": chunk["token_count"]
            }
            for chunk in embedded_chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(
            f"Successfully stored {len(ids)} chunks."
        )

    def get_collection_count(self):
        """
        Return the total number of stored chunks.
        """

        return self.collection.count()

    def delete_document(self, document_name):
        """
        Delete all chunks belonging to a document.
        """

        self.collection.delete(
            where={"document_name": document_name}
        )

        print(
            f"Deleted document: {document_name}"
        )
