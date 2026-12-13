
import json
from pathlib import Path
from datetime import datetime, timezone
import time

from dotenv import load_dotenv
from google import genai
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROMPT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "generated_prompts"
    / "sudden_drift_batch_06.txt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "gemini_explanations"
)

MODEL_NAME = "gemini-3.7-flash"


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found in project .env file."
        )

    if not PROMPT_PATH.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {PROMPT_PATH}"
        )

    with open(PROMPT_PATH, "r", encoding="utf-8") as file:
        prompt = file.read()

    print("CONNECTING TO GEMINI")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Prompt characters: {len(prompt)}")

    client = genai.Client(api_key=api_key)

    print("\nGENERATING EXPLANATION...")

    response = None

    for attempt in range(1, 4):
        try:
            print(f"Gemini request attempt {attempt}/3")

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            break

        except Exception as error:
            error_message = str(error)

            if "503" in error_message and attempt < 3:
                wait_time = 15 * attempt

                print(
                    f"Gemini temporarily unavailable. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise

    if response is None:
        raise RuntimeError("Gemini did not return a response.")

    explanation = response.text

    if not explanation or not explanation.strip():
        raise RuntimeError(
            "Gemini returned an empty explanation."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        OUTPUT_DIR / "sudden_drift_batch_06.txt"
    )

    metadata_path = (
        OUTPUT_DIR / "sudden_drift_batch_06_metadata.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(explanation)

    metadata = {
        "model": MODEL_NAME,
        "scenario": "sudden_drift",
        "batch": 6,
        "prompt_file": str(PROMPT_PATH.relative_to(PROJECT_ROOT)),
        "output_file": str(output_path.relative_to(PROJECT_ROOT)),
        "prompt_characters": len(prompt),
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nEXPLANATION GENERATED SUCCESSFULLY")
    print("=" * 60)
    print(f"Saved explanation: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Explanation length: {len(explanation)} characters")

    print("\nGENERATED EXPLANATION")
    print("=" * 60)
    print(explanation)


if __name__ == "__main__":
    main()
