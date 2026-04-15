# AI Engineering Project: Multi-Agent + RAG System

## Overview

This repo represents AI engineering system that combines Retrieval-Augmented Generation (RAG), LLM agents, and structured outputs using Azure OpenAI and LangChain.

It demonstrates how to build real-world AI applications that integrate:
- external knowledge sources (Wikipedia, embeddings, search)
- tool-using LLM agents
- structured data extraction
- scalable cloud AI services (Azure)

It is for learning, designing and experimentation for modern LLM application architecture.

---

## Key Features

### RAG Pipeline
- Embedding-based retrieval for contextual responses
- Semantic search over external knowledge sources

### LLM Agents (LangChain)
- Tool-using agents with Wikipedia integration
- Multi-step reasoning and decision making

### Structured Output Generation
- Pydantic-based schema extraction from LLM outputs
- Reliable parsing of unstructured text into structured data

### Azure OpenAI Integration
- Hosted LLM inference via Azure OpenAI
- Secure environment-based authentication

### Modular Architecture
- Separated components for RAG, agents, embeddings, and applications
- Reusable and extensible design

### Streamlit Application
- Simple interface for interacting with AI pipelines

---

## System Architecture

User Query  
↓  
Streamlit UI (optional)  
↓  
LLM Agent (LangChain)  
↓  
- Wikipedia Tool  
- RAG Retrieval (Embeddings)  
↓  
Azure OpenAI (LLM reasoning)  
↓  
Structured Output (Pydantic Models)  
↓  
Final Response

---

## Tech Stack

- Python 3.10+
- LangChain
- Azure OpenAI
- Azure AI Search
- Cosmos DB (optional storage layer)
- Wikipedia API
- Pydantic
- Streamlit
- python-dotenv

---

## Project Structure

AI-engineering/
│
├── Chatbot and langfuse/
├── Langchain/
├── RAG/
├── Embeddings/
├── LLM agents/
├── More Embeddings_semantics/
├── Streamlit app/
│
├── .gitignore
├── .env.example
├── requirements.txt
└── README.md

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/AI-engineering.git
cd AI-engineering
