
import os
from dotenv import load_dotenv
from groq import Groq


# Load environment variables
load_dotenv()


class GroqClient:
    """
    Handle communication with the Groq API.
    """

    def __init__(self):

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found in .env file."
            )

        self.model_name = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-120b"
        )

        self.client = Groq(api_key=api_key)

        print("Groq client initialized successfully.")

    def generate_response(self, prompt):

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            max_tokens=2048
        )

        answer = response.choices[0].message.content

        if not answer:
            raise ValueError(
                "Groq returned an empty response."
            )

        return answer

    def generate_answer(self, question, context):
        """
        Generate an answer using retrieved PDF context.
        """

        from generation.prompt_template import build_prompt

        prompt = build_prompt(question, context)

        return self.generate_response(prompt)
