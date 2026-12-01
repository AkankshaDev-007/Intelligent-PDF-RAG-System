
from generation.prompt_template import build_prompt


question = "What training programs does the company provide?"

context = """
Source: sample.pdf, Page: 2

Content: The company provides employee training programs.

Source: sample.pdf, Page: 3

Content: Employees receive professional development support.
"""

prompt = build_prompt(question, context)

print("\nGENERATED PROMPT")
print("----------------")

print(prompt)

print("\nPrompt generation successful!")

