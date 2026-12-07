import os
import cohere
from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.getenv("COHERE_API_KEY")

print("Key loaded:", bool(api_key))
print("Key prefix:", api_key[:8] if api_key else None)

client = cohere.ClientV2(api_key=api_key)

try:
    response = client.embed(
        texts=["Manish is an AI Engineer"],
        model="embed-english-light-v3.0",
        input_type="search_query",
        embedding_types=["float"]
    )

    print("Cohere API working!")
    print("Embedding dimensions:", len(response.embeddings.float[0]))

except Exception as e:
    print("Cohere API Error:", type(e).__name__, str(e))