from langchain_community.embeddings import FastEmbedEmbeddings

embedding = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    batch_size=16,
    threads=2
)

query = embedding.embed_query(
    "Manish is an AI Engineer"
)

print("Embedding successful!")
print("Dimensions:", len(query))