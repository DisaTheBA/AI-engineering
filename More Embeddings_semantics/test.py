import pandas as pd
from openai import AzureOpenAI
import os
from azure.search.documents import SearchClient
from langchain_community.vectorstores.azuresearch import AzureSearch
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core import Document
from azure.core.credentials import AzureKeyCredential
from dotenv import load_dotenv
load_dotenv()

df = pd.read_csv("cryptonews.csv")

# Select first 100
df = df.head(100)

# Combine title + text
df["content"] = df["title"] + " " + df["text"]

print(df.head())

# Initialize OpenAI client
client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-02-01",
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"]
)

# Create embeddings


def embed_text(text):
    response = client.embeddings.create(
        model="mandisa-cryptonews",
        input=text
    )
    return response.data[0].embedding


df["embedding"] = df["content"].apply(embed_text)

print(len(df["embedding"][0]))

search_endpoint = os.environ["AZURE_SEARCH_ENDPOINT"]
search_key = os.environ["AZURE_SEARCH_ADMIN_KEY"]
index_name = os.environ["AZURE_SEARCH_INDEX_NAME"]

# Create AzureSearch vector store
embeddings = AzureOpenAIEmbeddings(
    azure_deployment="crypto-embedding",  # <-- your deployment name
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    openai_api_version="2024-02-01"
)

# Create AzureSearch vector store
vector_store = AzureSearch(
    azure_search_endpoint=search_endpoint,
    azure_search_key=search_key,
    index_name=index_name,
    embedding_function=embeddings
)

# Create SearchClient
credential = AzureKeyCredential(search_key)

search_client = SearchClient(
    endpoint=search_endpoint,
    index_name=index_name,
    credential=credential
)

# Create documents for upload
docs = []

for i, row in df.iterrows():
    docs.append(
        Document(
            page_content=row["content"],
            metadata={
                "id": str(i),
                "sentiment": row["sentiment"],
                "source": row["source"],
                "subject": row["subject"],
                "url": row["url"]
            }
        )
    )


# Upload documents to Azure Search
vector_store.add_documents(docs)

print("Documents uploaded successfully!")

# perform vector search with metadata filtering
query = "What are the latest news on bitcoin prices?"

results = vector_store.similarity_search(
    query,
    k=5,
    filters="sentiment eq 'positive'"
)

for doc in results:
    print(doc.page_content)
    print("Sentiment:", doc.metadata["sentiment"])
    print("URL:", doc.metadata["url"])
    print("------")
