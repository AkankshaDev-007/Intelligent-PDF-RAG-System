
from generation.evidence_checker import EvidenceChecker
from generation.llm_client import GroqClient


# Initialize components
checker = EvidenceChecker()
groq = GroqClient()


sample_chunks = [
    {
        "text": "The company provides employee training programs.",
        "chunk_id": "chunk_1",
        "metadata": {
            "document_name": "sample.pdf",
            "page_number": 2
        },
        "similarity": 0.72
    },
    {
        "text": "Employees receive professional development support.",
        "chunk_id": "chunk_2",
        "metadata": {
            "document_name": "sample.pdf",
            "page_number": 3
        },
        "similarity": 0.68
    }
]


# Prepare evidence
evidence = checker.prepare_evidence(sample_chunks)

print("\nEVIDENCE PREPARATION")
print("--------------------")
print("Evidence available:", evidence["has_evidence"])
print("Sources:", evidence["sources"])


# Test evidence sufficiency
question = question = question = "What training programs does the company provide, and what is their duration?"

evaluation = checker.check_evidence_sufficiency(
    question,
    evidence["context"],
    groq
)

print("\nEVIDENCE SUFFICIENCY RESULT")
print("---------------------------")
print("Question:", question)
print("Status:", evaluation["status"])
print("Reason:", evaluation["reason"])
