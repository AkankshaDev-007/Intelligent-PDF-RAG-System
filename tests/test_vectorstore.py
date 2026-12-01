
from ingestion.pdf_loader import extract_pdf
from ingestion.chunker import chunk_pages
from embeddings.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore


# Step 1: Extract PDF
pages = extract_pdf(
    "data/sample_documents/sample.pdf"
)

# Step 2: Generate chunks
chunks = chunk_pages(
    pages,
    chunk_size=450,
    overlap=75
)

# Step 3: Generate embeddings
embedding_model = EmbeddingModel()

embedded_chunks = embedding_model.embed_documents(
    chunks
)

# Step 4: Initialize ChromaDB
vector_store = ChromaVectorStore()

# Step 5: Store embeddings
vector_store.add_chunks(embedded_chunks)

# Step 6: Verify storage
total_records = vector_store.get_collection_count()

print("\nCHROMADB RESULTS")
print("----------------")
print("Total stored records:", total_records)

assert total_records >= len(embedded_chunks)

print("\nChromaDB integration successful!")
