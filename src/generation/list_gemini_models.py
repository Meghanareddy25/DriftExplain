
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

print("AVAILABLE GEMINI MODELS")
print("=" * 60)

for model in client.models.list():
    name = getattr(model, "name", None)
    actions = getattr(model, "supported_actions", None)

    if name:
        print(f"\nModel: {name}")
        print(f"Supported actions: {actions}")
