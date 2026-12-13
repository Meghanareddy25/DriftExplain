
import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

print("Connecting to Gemini...")

response = client.models.generate_content(
    model="gemini-3.7-flash",
    contents="Explain machine learning data drift in exactly two sentences."
)

print("\nGEMINI RESPONSE")
print("=" * 50)
print(response.text)
print("\nGemini API connection successful.")
