#%% Setup
import os
from datasets import load_dataset
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableBranch, RunnableParallel
from langchain_openai import AzureChatOpenAI

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

llm = AzureChatOpenAI(
    azure_deployment="gpt-4.1",
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    openai_api_version="2024-02-01",
    temperature=0,
)
parser = StrOutputParser()

dataset = load_dataset("stanfordnlp/imdb")
train_data = dataset["train"]

#%% Part 1 — Input Guardrail Chain

# Step 1: Guardrail prompt — strict single-token output
guardrail_prompt = PromptTemplate(
    input_variables=["user_input"],
    template=(
        "You are an input classifier. Determine if the following text is a movie "
        "or film review (an opinion about a movie, even if very short). Gibberish, "
        "random words, questions, and non-review text should be rejected.\n\n"
        "Respond with exactly one word: REVIEW or NOT_REVIEW.\n\n"
        "Text: {user_input}\n\n"
        "Classification:"
    ),
)
guardrail_chain = guardrail_prompt | llm | parser

# Step 2: Sentiment classification chain (the "real work")
sentiment_prompt = PromptTemplate(
    input_variables=["review"],
    template=(
        "You are a sentiment classifier. Read the following movie review "
        "and classify its sentiment as exactly one word: Positive or Negative.\n\n"
        "Review: {review}\n\n"
        "Sentiment:"
    ),
)
sentiment_chain = sentiment_prompt | llm | parser

# Step 3: RunnableLambda to run the guardrail and tag the result
def run_guardrail(inputs: dict) -> dict:
    classification = guardrail_chain.invoke(
        {"user_input": inputs["user_input"]}
    ).strip().upper()
    is_review = classification == "REVIEW"
    return {**inputs, "is_review": is_review, "guardrail_result": classification}

# Step 4: RunnableBranch for conditional execution
#   - If NOT a review → stop and return rejection message
#   - If a review     → pass through to sentiment classification
def classify_sentiment(inputs: dict) -> str:
    prediction = sentiment_chain.invoke({"review": inputs["user_input"]}).strip()
    return f"Sentiment: {prediction}"

REJECTION_MSG = "Input is not a movie review. Please provide a valid review."

guarded_pipeline = (
    RunnableLambda(run_guardrail)
    | RunnableBranch(
        (lambda x: not x["is_review"], lambda x: REJECTION_MSG),
        RunnableLambda(classify_sentiment),
    )
)

#%% Test the guardrail pipeline

test_cases = [
    {"user_input": train_data[0]["text"][:200], "label": "Valid review from dataset"},
    {"user_input": "What is the capital of France?", "label": "Random question"},
    {"user_input": "banana banana banana", "label": "Gibberish"},
    {"user_input": "This movie was great!", "label": "Short but valid review"},
]

print("=" * 70)
print("INPUT GUARDRAIL PIPELINE TEST")
print("=" * 70)

for i, test in enumerate(test_cases):
    result = guarded_pipeline.invoke({"user_input": test["user_input"]})
    print(f"\n[{i+1}] {test['label']}")
    print(f"    Input:  {test['user_input'][:80]}...")
    print(f"    Output: {result}")

#%% Part 2 — Dynamic Theme Extraction

# Chain 1: Sentiment reversal
reversal_prompt = PromptTemplate(
    input_variables=["review"],
    template=(
        "You are a sentiment reversal expert. Rewrite the following movie review "
        "so that it expresses the OPPOSITE sentiment, while keeping the same general "
        "topic and structure. If the original is positive, make it negative. "
        "If the original is negative, make it positive.\n\n"
        "Original review: {review}\n\n"
        "Rewritten review with opposite sentiment:"
    ),
)
reversal_chain = reversal_prompt | llm | parser

# Chain 2: Adjective extraction
adjective_prompt = PromptTemplate(
    input_variables=["review"],
    template=(
        "Extract all adjectives from the following movie review. "
        "Return them as a comma-separated list inside square brackets. "
        "Do not include any other text.\n\n"
        "Example:\n"
        "Review: Ahh, this movie was so bad, I even had the most perfect nap during it.\n"
        "Adjectives: [bad, perfect]\n\n"
        "Review: {review}\n\n"
        "Adjectives:"
    ),
)
adjective_chain = adjective_prompt | llm | parser

# Chain 3: Theme extraction — single-word, auto-detected from the review
theme_prompt = PromptTemplate(
    input_variables=["review"],
    template=(
        "Identify the single most dominant theme of the following movie review. "
        "Respond with exactly one lowercase word (e.g. love, war, friendship, "
        "revenge, family, horror, comedy, betrayal).\n\n"
        "Review: {review}\n\n"
        "Theme:"
    ),
)
theme_chain = theme_prompt | llm | parser

# Chain 4: Haiku generation
haiku_prompt = PromptTemplate(
    input_variables=["adjectives", "theme"],
    template=(
        "Write a haiku (3 lines: 5 syllables, 7 syllables, 5 syllables) "
        "about the theme '{theme}'. You MUST use at least some of the following "
        "adjectives in the haiku: {adjectives}\n\n"
        "Return only the haiku, nothing else.\n\n"
        "Haiku:"
    ),
)
haiku_chain = haiku_prompt | llm | parser

# --- Full automated pipeline ---
# Step 1: Reverse the review
# Step 2: In PARALLEL, extract adjectives + theme from the reversed review
# Step 3: Feed both into the haiku chain

def reverse_review(inputs: dict) -> dict:
    reversed_text = reversal_chain.invoke({"review": inputs["review"]}).strip()
    return {**inputs, "reversed_review": reversed_text}

def extract_adjectives_and_theme(inputs: dict) -> dict:
    """RunnableParallel runs adjective + theme extraction concurrently."""
    parallel = RunnableParallel(
        adjectives=RunnableLambda(
            lambda x: adjective_chain.invoke({"review": x["reversed_review"]}).strip()
        ),
        theme=RunnableLambda(
            lambda x: theme_chain.invoke({"review": x["reversed_review"]}).strip().lower().split()[0]
        ),
    )
    result = parallel.invoke(inputs)
    return {**inputs, **result}

def generate_haiku(inputs: dict) -> dict:
    haiku = haiku_chain.invoke({
        "adjectives": inputs["adjectives"],
        "theme": inputs["theme"],
    }).strip()
    return {**inputs, "haiku": haiku}

automated_pipeline = (
    RunnableLambda(reverse_review)
    | RunnableLambda(extract_adjectives_and_theme)
    | RunnableLambda(generate_haiku)
)

#%% Test the automated pipeline on different reviews

test_reviews = [
    train_data[0]["text"][:300],
    "A beautiful love story that brought tears to my eyes. The chemistry between the leads was undeniable.",
    "Non-stop action from start to finish. Explosions, car chases, and fight scenes kept me on the edge of my seat.",
    "A chilling horror film that made me sleep with the lights on for a week.",
]

print("\n" + "=" * 70)
print("AUTOMATED PIPELINE: Review -> Reverse -> [Adjectives + Theme] -> Haiku")
print("=" * 70)

for i, review in enumerate(test_reviews):
    result = automated_pipeline.invoke({"review": review})
    print(f"\n[{i+1}] Original:  {review[:80]}...")
    print(f"    Reversed:  {result['reversed_review'][:80]}...")
    print(f"    Theme:     {result['theme']}")
    print(f"    Adjectives:{result['adjectives']}")
    print(f"    Haiku:\n      {result['haiku'].replace(chr(10), chr(10) + '      ')}")
