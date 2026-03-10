import os
from litellm import completion
from dotenv import load_dotenv

load_dotenv()

model = os.getenv('LITELLM_MODEL')
location = os.getenv('VERTEX_LOCATION', 'us-central1')

print(f"Testing Vertex AI Enterprise Connection")
print(f"Model: {model}")
print(f"Location: {location}")

try:
    response = completion(
        model=model,
        messages=[{'role': 'user', 'content': 'What is the capital of France?'}],
        vertex_location=location
    )
    print("\nSUCCESS! Response:")
    print(response.choices[0].message.content)
except Exception as e:
    print(f"\nFAILURE: {e}")