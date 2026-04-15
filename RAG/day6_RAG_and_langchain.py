# %% Imports

import pandas as pd
import ast
import os
import hashlib
import json
from dotenv import load_dotenv
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_community.vectorstores.azuresearch import AzureSearch
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
)
from azure.core.credentials import AzureKeyCredential
from langfuse.langchain import CallbackHandler
from langfuse import Langfuse

load_dotenv()

# %% Task 2: DATA PREPARATION

df = pd.read_csv("cryptonews.csv")
df = df.head(2000)

df = df.dropna(subset=["text", "title"])

df["date"] = pd.to_datetime(df["date"]).dt.date

df["sentiment"] = df["sentiment"].apply(lambda x: ast.literal_eval(x)["class"])

print(f"Rows after cleaning: {len(df)}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Sentiment distribution:\n{df['sentiment'].value_counts()}")
print(f"\nSample row:\n{df.iloc[0]}")

# %% Task 3: INDEX WITH AZURE AI SEARCH

INDEX_NAME = "mandisa-rag"

embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment="text-embedding-3-small",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-12-01-preview",
)

# %% Define and create the index programmatically
index_client = SearchIndexClient(
    endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
    credential=AzureKeyCredential(os.getenv("AZURE_SEARCH_KEY")),
)

fields = [
    SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
    SearchableField(name="content", type=SearchFieldDataType.String),
    SimpleField(name="date", type=SearchFieldDataType.String, filterable=True, sortable=True, facetable=True),
    SimpleField(name="source", type=SearchFieldDataType.String, filterable=True, facetable=True),
    SimpleField(name="subject", type=SearchFieldDataType.String, filterable=True, facetable=True),
    SimpleField(name="sentiment_class", type=SearchFieldDataType.String, filterable=True, facetable=True),
    SimpleField(name="url", type=SearchFieldDataType.String, filterable=False),
    SearchField(
        name="content_vector",
        type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
        searchable=True,
        vector_search_dimensions=1536,
        vector_search_profile_name="myHnswProfile",
    ),
    SearchableField(name="metadata", type=SearchFieldDataType.String),
]

vector_search = VectorSearch(
    algorithms=[HnswAlgorithmConfiguration(name="myHnsw")],
    profiles=[VectorSearchProfile(name="myHnswProfile", algorithm_configuration_name="myHnsw")],
)

existing_indexes = [idx.name for idx in index_client.list_indexes()]
if INDEX_NAME in existing_indexes:
    print(f"Index '{INDEX_NAME}' already exists, deleting and recreating...")
    index_client.delete_index(INDEX_NAME)

index = SearchIndex(name=INDEX_NAME, fields=fields, vector_search=vector_search)
result = index_client.create_or_update_index(index)
print(f"Index '{result.name}' created successfully")

# %% Upload documents to the index
search_client = SearchClient(
    endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
    index_name=INDEX_NAME,
    credential=AzureKeyCredential(os.getenv("AZURE_SEARCH_KEY")),
)


def generate_id(text):
    return hashlib.md5(text.encode()).hexdigest()


batch_size = 100
texts = [f"{row['title']}\n\n{row['text']}" for _, row in df.iterrows()]
total_batches = (len(texts) + batch_size - 1) // batch_size

for i in range(0, len(texts), batch_size):
    batch_texts = texts[i : i + batch_size]
    batch_rows = df.iloc[i : i + batch_size]
    batch_vectors = embeddings.embed_documents(batch_texts)

    documents = []
    for text, vector, (_, row) in zip(batch_texts, batch_vectors, batch_rows.iterrows()):
        documents.append({
            "id": generate_id(text),
            "content": text,
            "content_vector": vector,
            "date": str(row["date"]),
            "source": row["source"],
            "subject": row["subject"],
            "sentiment_class": row["sentiment"],
            "url": row["url"],
            "metadata": json.dumps({
                "date": str(row["date"]),
                "source": row["source"],
                "subject": row["subject"],
                "sentiment_class": row["sentiment"],
                "url": row["url"],
            }),
        })

    search_client.upload_documents(documents)
    print(f"Uploaded batch {i // batch_size + 1}/{total_batches}")

print("Indexing complete!")

# %% Connect LangChain vector store for retrieval
vector_store = AzureSearch(
    azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
    azure_search_key=os.getenv("AZURE_SEARCH_KEY"),
    index_name=INDEX_NAME,
    embedding_function=embeddings.embed_query,
)

# %% Task 4: RAG PIPELINE

llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT_LLM"),
    azure_deployment="o4-mini",
    api_key=os.getenv("AZURE_OPENAI_API_KEY_LLM"),
    api_version="2024-12-01-preview",
)

RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are a crypto news analyst. Answer the question based ONLY on the following context.
        Include the source URLs and dates for each piece of information you reference.
        If the context doesn't contain relevant information, say so.
        Summarize clearly and concisely.
    

Context:
{context}

Question: {question}

Answer:"""
)


def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[{doc.metadata.get('date')}] ({doc.metadata.get('source')}) "
        f"{doc.page_content}\n"
        f"URL: {doc.metadata.get('url')}"
        for doc in docs
    )


def retrieve_with_filter(question, date_filter=None, top_k=5):
    filters = f"date eq '{date_filter}'" if date_filter else None
    results = vector_store.similarity_search(
        query=question,
        k=top_k,
        filters=filters,
    )
    return results


langfuse = Langfuse()
trace_id = langfuse.create_trace_id()
langfuse_handler = CallbackHandler(trace_context={"trace_id": trace_id})

question = "Are there any news about Bitcoin from December 18, 2023?"
retrieved_docs = retrieve_with_filter(
    question=question,
    date_filter="2023-12-18",
    top_k=5,
)

print(f"\nRetrieved {len(retrieved_docs)} documents:")
for i, doc in enumerate(retrieved_docs, 1):
    print(f"  {i}. [{doc.metadata.get('date')}] {doc.page_content[:80]}...")

rag_chain = (
    {"context": lambda x: format_docs(retrieved_docs), "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke(question, config={"callbacks": [langfuse_handler]})
print(f"\nQuestion: {question}")
print(f"\nAnswer:\n{answer}")
print(f"\nLangfuse trace ID: {trace_id}")
try:
    print(f"Langfuse trace URL: {langfuse.get_trace_url(trace_id=trace_id)}")
except Exception:
    print(f"(Could not generate trace URL -- is Langfuse server running at {os.getenv('LANGFUSE_BASE_URL')}?)")

# %% Task 5: EVALUATE RAG PIPELINE WITH RAGAS

from openai import AsyncAzureOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas import evaluate
from ragas.metrics import LLMContextPrecisionWithReference, AnswerRelevancy, LLMContextRecall
from datasets import Dataset

azure_eval_client = AsyncAzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-12-01-preview",
)

ragas_llm = llm_factory("gpt-4.1", client=azure_eval_client)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

retrieved_context_texts = [doc.page_content for doc in retrieved_docs]

reference = (
    "On December 18, 2023, multiple Bitcoin-related articles were published. "
    "Bitcoin fell to around $41,000 while VanEck's CEO predicted a new all-time high within 12 months. "
    "Market analysis suggested Bitcoin may remain under pressure but is unlikely to collapse due to ETF optimism. "
    "Blockstream CEO Adam Back said Bitcoin ETFs could propel BTC price to $100,000."
)

dataset = Dataset.from_dict({
    "user_input": [question],
    "response": [answer],
    "retrieved_contexts": [retrieved_context_texts],
    "reference": [reference],
})

metrics = [
    LLMContextPrecisionWithReference(),
    AnswerRelevancy(),
    LLMContextRecall(),
]

results = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=ragas_llm,
    embeddings=ragas_embeddings,
)

print("\n=== RAGAS Evaluation Results ===")
results_df = results.to_pandas()
print(results_df)

# %% Task 6: LOG RAGAS SCORES TO LANGFUSE

print("Available columns:", results_df.columns.tolist())

metric_columns = [
    col for col in results_df.columns
    if col not in ("user_input", "retrieved_contexts", "response", "reference")
]

for metric_name in metric_columns:
    score_value = results_df[metric_name].iloc[0]
    if pd.notna(score_value):
        langfuse.create_score(
            trace_id=trace_id,
            name=metric_name,
            value=float(score_value),
            comment=f"RAGAS {metric_name} score for Bitcoin Dec 18 query",
        )
        print(f"Logged {metric_name}: {score_value:.4f}")

langfuse.flush()
print(f"\nRAGAS scores logged to Langfuse!")
print(f"Trace ID: {trace_id}")
try:
    print(f"Trace URL: {langfuse.get_trace_url(trace_id=trace_id)}")
except Exception:
    print(f"(Could not generate trace URL -- is Langfuse server running at {os.getenv('LANGFUSE_BASE_URL')}?)")

# %%
