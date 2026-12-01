
from generation.llm_client import GeminiClient
from google.genai import errors


gemini = GeminiClient()

prompt = "Reply with exactly: Gemini connection successful."

try:
    response = gemini.generate_response(prompt)

    print("\nGEMINI API TEST")
    print("----------------")
    print("Model:", gemini.model_name)
    print("Response:", response)
    print("\nGemini API integration successful!")

except errors.APIError as e:
    print("\nGEMINI API ERROR")
    print("----------------")
    print("Error code:", e.code)
    print("Error message:", e.message)

except Exception as e:
    print("\nUNEXPECTED ERROR")
    print(type(e).__name__, str(e))
