
from generation.llm_client import GroqClient
from generation.answer_validator import AnswerValidator


# Initialize components
groq = GroqClient()
validator = AnswerValidator(groq)


# Sample document context
context = """
The company provides employee training programs.
Employees receive professional development support.
"""

# Test 1: Supported answer
question = "What support does the company provide?"

answer = (
   
    "The company provides employee training programs "
    "for a duration of 6 months."
)


result = validator.validate_answer(
    question,
    context,
    answer
)

print("\nANSWER VALIDATION RESULT")
print("------------------------")
print("Status:", result["status"])
print("Reason:", result["reason"])
