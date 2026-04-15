# %% Importing libraries
import os
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import create_agent

# Defining the Azure endpoint, API key, and API version
AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_API_VERSION = "2024-12-01-preview"
MODEL_NAME = "o4-mini"


# Defining the Pydantic model for the movie review
class MovieReview(BaseModel):
    """Structured representation of a parsed movie review."""
    movie_name: str = Field(description="Title of the movie being reviewed")
    review_sentiment: Literal["positive", "negative"] = Field(
        description="Overall sentiment of the review")
    lead_actor_name: str = Field(
        description="Name of the lead actor in the movie")
    director_name: str = Field(description="Name of the director of the movie")


# Defining the function to get the model
def get_model():
    return init_chat_model(
        model=MODEL_NAME,
        model_provider="azure_openai",
        azure_endpoint=AZURE_ENDPOINT,
        api_key=AZURE_API_KEY,
        api_version=AZURE_API_VERSION,
    )


# Defining the function to build the review prompt
def build_review_prompt(review: str) -> str:
    return (
        "You are a movie review analyst. Given the following review, extract:\n"
        "1. The movie name (from the review)\n"
        "2. The review sentiment (positive or negative)\n"
        "3. The lead actor name (use the Wikipedia tool to look up the movie)\n"
        "4. The director name (use the Wikipedia tool to look up the movie)\n\n"
        f"Review:\n{review}\n\n"
        "Use the Wikipedia tool to search for the movie and find the lead actor and director. "
        "Once you have all the information, provide your final answer in this exact format:\n"
        "Movie: <name>\nSentiment: <positive or negative>\nLead Actor: <name>\nDirector: <name>"
    )


# Defining the function to print the agent trace
def print_agent_trace(response: dict) -> None:
    """Print tool calls, tool results, and the agent's final answer."""
    for msg in response["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"  [Tool Call] {tc['name']}: {tc['args']}")
        if msg.type == "tool":
            print(f"  [Tool Result] {msg.content[:200]}...")
        if msg.type == "ai" and msg.content and not msg.tool_calls:
            print(f"\n  Agent Final Answer:\n  {msg.content}")


# Defining the function to run the agent pipeline
def run_agent_pipeline(agent, structured_model, review: str, label: str) -> MovieReview:
    """Run the full agent pipeline: agent lookup -> structured Pydantic output."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    try:
        prompt = build_review_prompt(review)
        response = agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]})
        print_agent_trace(response)

        final_answer = response["messages"][-1].content
        result = structured_model.invoke(
            f"Parse the following into the required fields:\n\n{final_answer}"
        )
        print(f"\n  Structured Output: {result}")
        return result

    except Exception as e:
        print(f"  Pipeline failed: {e}")
        raise


# %% Main function
if __name__ == "__main__":
    model = get_model()
    structured_model = model.with_structured_output(MovieReview)

    wikipedia_tool = WikipediaQueryRun(
        api_wrapper=WikipediaAPIWrapper(
            top_k_results=1, doc_content_chars_max=2000)
    )
    agent = create_agent(model, [wikipedia_tool])

    # --- Reviews ---
    inception_review = (
        '"Inception" is an overly complex and confusing film that fails to engage audiences. '
        "The convoluted narrative and excessive exposition bog down the pacing, "
        "making it a frustrating viewing experience."
    )

    rush_hour_review = (
        '"Rush Hour" is an overly complex and confusing film that fails to engage audiences. '
        "The convoluted narrative and excessive exposition bog down the pacing, "
        "making it a frustrating viewing experience."
    )

    # %% Task 1: Structured output using only model knowledge (no tools)
    print("="*60)
    print("  Task 1: Structured Output (model knowledge only)")
    print("="*60)
    result_task1 = structured_model.invoke(
        "Parse the following movie review and extract the required fields. "
        f"Use your knowledge to identify the lead actor and director:\n\n{inception_review}"
    )
    print(f"  {result_task1}")

    # %% Task 2: Agent + Wikipedia tool with Inception
    run_agent_pipeline(agent, structured_model, inception_review,
                       "Task 2: Agent + Wikipedia (Inception)")

    # %% Task 3: Swap to Rush Hour and verify correctness
    run_agent_pipeline(agent, structured_model, rush_hour_review,
                       "Task 3: Agent + Wikipedia (Rush Hour)")

# %%
