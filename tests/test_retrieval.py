
from embeddings.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore
from retrieval.retriever import Retriever
from retrieval.relevance_checker import RelevanceChecker


# Initialize components
embedding_model = EmbeddingModel()
vector_store = ChromaVectorStore()

retriever = Retriever(
    vector_store,
    embedding_model
)

checker = RelevanceChecker(
    similarity_threshold=0.50
)

# Ask a question
query = "What are the employee training requirements?"

# Retrieve relevant chunks
results = retriever.retrieve(
    query=query,
    top_k=5
)

# Check relevance
evaluation = checker.check_relevance(results)

print("\nSEMANTIC RETRIEVAL RESULTS")
print("--------------------------")

print("Question:", query)

print("Retrieved chunks:", len(results))

print("Relevant chunks:", len(
    evaluation["relevant_chunks"]
))

for chunk in evaluation["relevant_chunks"]:

    print("\nChunk ID:", chunk["chunk_id"])

    print(
        "Document:",
        chunk["metadata"]["document_name"]
    )

    print(
        "Page:",
        chunk["metadata"]["page_number"]
    )

    print(
        "Similarity:",
        round(chunk["similarity"], 4)
    )

    print("Text:", chunk["text"][:300])
