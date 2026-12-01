
class RelevanceChecker:
    """
    Evaluate retrieved chunks and identify
    potentially relevant document evidence.
    """

    def __init__(self, similarity_threshold=0.45):
        self.similarity_threshold = similarity_threshold

    def check_relevance(self, retrieved_chunks):

        if not retrieved_chunks:
            return {
                "is_relevant": False,
                "relevant_chunks": [],
                "reason": "No document evidence retrieved."
            }

        relevant_chunks = [
            chunk
            for chunk in retrieved_chunks
            if chunk["similarity"] >= self.similarity_threshold
        ]

        if not relevant_chunks:
            return {
                "is_relevant": False,
                "relevant_chunks": [],
                "reason": "Retrieved content does not meet the relevance threshold."
            }

        return {
            "is_relevant": True,
            "relevant_chunks": relevant_chunks,
            "reason": "Potentially relevant evidence retrieved."
        }
