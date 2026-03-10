import os
from litellm import completion
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY is not set. Load it from your environment before running this script.")

model = "gemini/gemini-3.1-pro-preview"

print(f"Testing model: {model} using direct API Key")
try:
    response = completion(
        model=model,
        messages=[{'role': 'user', 'content': 'What is the capital of France?'}]
    )
    print("Response:")
    print(response.choices[0].message.content)
except Exception as e:
    print(f"\nError: {e}")
