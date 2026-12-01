
import json


class EvidenceChecker:
    """
    Prepare retrieved evidence and evaluate
    whether it sufficiently supports a question.
    """

    def prepare_evidence(self, retrieved_chunks):

        if not retrieved_chunks:
            return {
                "has_evidence": False,
                "context": "",
                "sources": [],
                "message": "No supporting evidence found."
            }

        context_parts = []
        sources = []

        for chunk in retrieved_chunks:

            metadata = chunk["metadata"]

            document_name = metadata["document_name"]
            page_number = metadata["page_number"]

            context_parts.append(
                f"Source: {document_name}, "
                f"Page: {page_number}\n"
                f"Content: {chunk['text']}"
            )

            source = {
                "document_name": document_name,
                "page_number": page_number
            }

            if source not in sources:
                sources.append(source)

        return {
            "has_evidence": True,
            "context": "\n\n".join(context_parts),
            "sources": sources,
            "message": "Evidence prepared for validation."
        }

    def check_evidence_sufficiency(
        self,
        question,
        context,
        groq_client
    ):
        """
        Use Groq to evaluate whether the context
        contains sufficient evidence to answer.
        """

        if not context.strip():
            return {
                "status": "INSUFFICIENT",
                "reason": "No evidence was provided."
            }

        prompt = f"""
You are an evidence evaluator for a PDF question-answering system.

Evaluate whether the DOCUMENT CONTEXT contains information
that directly supports answering the QUESTION.

Return exactly one JSON object with these keys:
- status: SUFFICIENT, PARTIAL, or INSUFFICIENT
- reason: a short explanation

Rules:
1. Use only the provided document context.
2. Do not use outside knowledge.
3. Similarity of wording alone does not establish sufficiency.
4. Return SUFFICIENT only when all parts of the question
   are supported by the context.
5. Return PARTIAL when the context supports at least
   one requested detail, even if other requested
   details are missing. For example, if the context
   confirms that training programs exist but does not
   state their duration, return PARTIAL.
6. Return INSUFFICIENT when none of the requested
   information is supported.

QUESTION:
{question}

DOCUMENT CONTEXT:
{context}

Return JSON only.
"""

        response = groq_client.generate_response(prompt)

        try:
            result = json.loads(response)

            status = result.get("status", "").upper()

            if status not in (
                "SUFFICIENT",
                "PARTIAL",
                "INSUFFICIENT"
            ):
                raise ValueError("Invalid evidence status.")

            return {
                "status": status,
                "reason": result.get("reason", "")
            }

        except (json.JSONDecodeError, ValueError):
            return {
                "status": "INSUFFICIENT",
                "reason": "Evidence evaluation returned an invalid response."
            }
