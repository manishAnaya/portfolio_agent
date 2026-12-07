import os
from dotenv import load_dotenv
from langchain_cohere import CohereEmbeddings

load_dotenv()

api_key = os.getenv("COHERE_API_KEY")

print("Key loaded:", bool(api_key))
print("Key prefix:", api_key[:8] if api_key else None)
print("Key length:", len(api_key) if api_key else 0)

embedding = CohereEmbeddings(
    model="embed-english-light-v3.0",
    cohere_api_key=api_key
)

try:
    vector = embedding.embed_query("Testing Cohere from Render")

    print("SUCCESS")
    print("Dimensions:", len(vector))

except Exception as e:
    print("FAILED:", type(e).__name__)
    print("ERROR:", str(e))