import numpy as np
from ingestion.pdf_loader import extract_pdf
from ingestion.chunker import chunk_pages
from embeddings.embedding_model import EmbeddingModel


# Step 1: Extract PDF pages
pages = extract_pdf(
    "data/sample_documents/sample.pdf"
)

# Step 2: Generate chunks
chunks = chunk_pages(
    pages,
    chunk_size=450,
    overlap=75
)

# Step 3: Load embedding model
embedding_model = EmbeddingModel()

# Step 4: Generate document embeddings
embedded_chunks = embedding_model.embed_documents(chunks)

# Step 5: Generate a question embedding
query = "What is the role of a training coordinator?"

query_embedding = embedding_model.embed_query(query)

# Step 6: Display results
print("\nEMBEDDING RESULTS")
print("-----------------")

print("Total chunks:", len(embedded_chunks))

if embedded_chunks:
    first_chunk = embedded_chunks[0]

    print("Chunk ID:", first_chunk["chunk_id"])
    print("Embedding dimensions:", len(first_chunk["embedding"]))
    print("Query dimensions:", len(query_embedding))

    print(
        "Vector norm:",
        round(
            float(np.linalg.norm(first_chunk["embedding"])),
            4
        )
    )

    print("\nFirst 10 embedding values:")
    print(first_chunk["embedding"][:10])

    print("\nEmbedding generation successful!")
