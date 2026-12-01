
from generation.llm_client import GroqClient
from generation.evidence_checker import EvidenceChecker
from generation.answer_validator import AnswerValidator


# Initialize components
groq = GroqClient()
checker = EvidenceChecker()
validator = AnswerValidator(groq)


# Prepare sample PDF evidence
sample_chunks = [
    {
        "text": "The company provides employee training programs.",
        "chunk_id": "chunk_1",
        "metadata": {
            "document_name": "sample.pdf",
            "page_number": 2
        }
    },
    {
        "text": "Employees receive professional development support.",
        "chunk_id": "chunk_2",
        "metadata": {
            "document_name": "sample.pdf",
            "page_number": 3
        }
    }
]


# Prepare evidence
evidence = checker.prepare_evidence(sample_chunks)

question = "What training support does the company provide?"


if not evidence["has_evidence"]:

    print("No document evidence retrieved.")

else:

    # Stage 1: Evaluate evidence sufficiency
    evaluation = checker.check_evidence_sufficiency(
        question,
        evidence["context"],
        groq
    )

    print("\nEVIDENCE EVALUATION")
    print("-------------------")
    print("Status:", evaluation["status"])
    print("Reason:", evaluation["reason"])

    if evaluation["status"] == "INSUFFICIENT":

        print("\nANSWER")
        print("------")
        print(
            "I couldn't find sufficient information "
            "in the uploaded documents to answer this question."
        )

    else:

        # Stage 2: Generate answer
        answer = groq.generate_answer(
            question,
            evidence["context"]
        )

        print("\nANSWER GENERATED")
        print("----------------")
        print(answer)

        # Stage 3: Validate generated answer
        validation = validator.validate_answer(
            question,
            evidence["context"],
            answer
        )

        print("\nANSWER VALIDATION")
        print("-----------------")
        print("Status:", validation["status"])
        print("Reason:", validation["reason"])

        # Stage 4: Display only validated answers
        if validation["status"] == "VALID":

            print("\nFINAL ANSWER")
            print("------------")
            print(answer)

        elif validation["status"] == "PARTIAL":

            print("\nPARTIAL ANSWER")
            print("--------------")
            print(answer)
            print(
                "\nNote: Some details may not be fully "
                "supported by the uploaded documents."
            )

        else:

            print("\nANSWER REJECTED")
            print("---------------")
            print(
                "The generated answer could not be "
                "verified against the uploaded documents."
            )

        # Display sources only for accepted answers
        if validation["status"] in ("VALID", "PARTIAL"):

            print("\nSOURCES")
            print("-------")

            for source in evidence["sources"]:
                print(
                    source["document_name"],
                    "- Page",
                    source["page_number"]
                )
