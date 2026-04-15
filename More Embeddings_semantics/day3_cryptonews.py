import pandas as pd
import os
import ast
from dotenv import load_dotenv

from langchain_community.vectorstores import AzureSearch
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.documents import Document
from azure.search.documents.indexes.models import (
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SimpleField,
)


# Load environment variables

load_dotenv()


# Load dataset

df = pd.read_csv("cryptonews.csv")

# Select first 100 rows
df = df.head(100)

# Combine title + text into one field
df["content"] = df["title"] + " " + df["text"]
df["sentiment"] = df["sentiment"].apply(lambda x: ast.literal_eval(x)["class"])

print("Dataset loaded successfully")
print(df.head())


# Azure AI Search credentials

search_endpoint = os.environ["AZURE_SEARCH_ENDPOINT"]
search_key = os.environ["AZURE_SEARCH_ADMIN_KEY"]
index_name = os.environ["AZURE_SEARCH_INDEX_NAME"]


# Create Azure OpenAI Embeddings

embeddings = AzureOpenAIEmbeddings(
    azure_deployment="mandisa-cryptonews",  # <-- PUT YOUR DEPLOYMENT NAME HERE
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    openai_api_version="2024-02-01"
)

print("Embedding engine ready")


# Create Azure AI Search Vector Store

fields = [
    SimpleField(name="id", type=SearchFieldDataType.String,
                key=True, filterable=True),
    SearchableField(name="content", type=SearchFieldDataType.String),
    SearchField(
        name="content_vector",
        type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
        searchable=True,
        vector_search_dimensions=1536,
        vector_search_profile_name="myHnswProfile",
    ),
    SimpleField(name="metadata", type=SearchFieldDataType.String),
    SimpleField(name="sentiment",
                type=SearchFieldDataType.String, filterable=True),
    SimpleField(name="source", type=SearchFieldDataType.String,
                filterable=True),
    SimpleField(name="subject", type=SearchFieldDataType.String,
                filterable=True),
    SimpleField(name="url", type=SearchFieldDataType.String, filterable=True),
]

vector_store = AzureSearch(
    azure_search_endpoint=search_endpoint,
    azure_search_key=search_key,
    index_name=index_name,
    embedding_function=embeddings,
    fields=fields,
)

print("Connected to Azure AI Search")


# Convert DataFrame to LangChain Documents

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

print("Documents prepared")


# Upload documents to Azure Search

vector_store.add_documents(docs)

print("Documents uploaded successfully!")


# Perform Vector Search with Sentiment Filter

query = "What are the latest news on bitcoin prices?"

results = vector_store.similarity_search(
    query,
    k=5,
    filters="sentiment eq 'positive'"
)

print("Sentiment values:", df["sentiment"].unique())

print("\nSearch Results (Positive Sentiment):\n")

for doc in results:
    print(doc.page_content)
    print("Sentiment:", doc.metadata.get("sentiment", "N/A"))
    print("URL:", doc.metadata.get("url", "N/A"))
    print("------")
