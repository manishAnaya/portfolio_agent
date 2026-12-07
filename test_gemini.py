import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    output_dimensionality=768
)

query_vector = embedding.embed_query(
    "Manish is a Senior Flutter and AI Engineer"
)

document_vectors = embedding.embed_documents([
    "Manish has experience in Flutter development.",
    "Manish works with LangChain and RAG."
])

print("Gemini embedding successful!")
print("Query dimensions:", len(query_vector))
print("Document dimensions:", len(document_vectors[0]))