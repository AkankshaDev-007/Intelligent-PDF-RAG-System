
import json


class AnswerValidator:
    """
    Validate generated answers against retrieved evidence.
    """

    def __init__(self, groq_client):
        self.groq = groq_client

    def validate_answer(self, question, context, answer):

        if not answer.strip() or not context.strip():
            return {
                "status": "INVALID",
                "reason": "Answer or supporting context is empty."
            }

        prompt = f"""
You are an answer validation system for a PDF RAG application.

Check whether the generated answer is supported by the
provided document context.

Return exactly one JSON object with these keys:
- status: VALID, PARTIAL, or INVALID
- reason: short explanation

Rules:
1. Use only the provided document context.
2. VALID means all factual claims are supported.
3. PARTIAL means some claims are supported but others
   are unsupported or incomplete.
4. INVALID means the answer is unsupported or contradicts
   the document context.
5. Do not use outside knowledge.
6. Do not treat citations alone as proof of correctness.

QUESTION:
{question}

DOCUMENT CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Return JSON only.
"""

        response = self.groq.generate_response(prompt)

        try:
            result = json.loads(response)

            status = result.get("status", "").upper()

            if status not in ("VALID", "PARTIAL", "INVALID"):
                raise ValueError("Invalid validation status.")

            return {
                "status": status,
                "reason": result.get("reason", "")
            }

        except (json.JSONDecodeError, ValueError):
            return {
                "status": "INVALID",
                "reason": "Answer validation returned an invalid response."
            }
