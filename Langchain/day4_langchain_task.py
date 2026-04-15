#%% Task 1 — Setup & Sentiment Classification Chain
import os
import time
from datasets import load_dataset
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import AzureChatOpenAI

load_dotenv()

dataset = load_dataset("stanfordnlp/imdb")
train_data = dataset["train"]

llm = AzureChatOpenAI(
    azure_deployment="gpt-4.1",
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    openai_api_version="2024-02-01",
    temperature=0,
)
parser = StrOutputParser()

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

print("Prompt preview:")
print(sentiment_prompt.format(review=train_data[0]["text"][:200]))

#%% Task 2 — Evaluate on 20 Positive + 20 Negative, Calculate Accuracy
label_map = {0: "Negative", 1: "Positive"}

positive_samples = [ex for ex in train_data if ex["label"] == 1][:20]
negative_samples = [ex for ex in train_data if ex["label"] == 0][:20]
samples = positive_samples + negative_samples

correct = 0
total = len(samples)

for i, sample in enumerate(samples):
    true_label = label_map[sample["label"]]

    for attempt in range(5):
        try:
            prediction = sentiment_chain.invoke({"review": sample["text"]}).strip()
            break
        except Exception as e:
            if "429" in str(e):
                wait = 60 * (attempt + 1)
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                raise

    is_correct = prediction == true_label
    correct += int(is_correct)
    status = "CORRECT" if is_correct else "WRONG"
    print(f"[{i+1}/{total}] True: {true_label} | Predicted: {prediction} {status}")
    time.sleep(10)

accuracy = correct / total * 100
print(f"\nAccuracy: {correct}/{total} = {accuracy:.1f}%")

#%% Task 3 — Sentiment Reversal Chain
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

print("\n" + "=" * 60)
print("SENTIMENT REVERSAL DEMO")
print("=" * 60)

demo_positive = "I watch this movie every single night, the main actor is dreamy and I am in love with the story."
demo_negative = "This movie was terrible, the acting was wooden and the plot made no sense at all."

for label, review in [("Positive", demo_positive), ("Negative", demo_negative)]:
    reversed_review = reversal_chain.invoke({"review": review})
    print(f"\n[{label} -> Reversed]")
    print(f"  Original:  {review}")
    print(f"  Reversed:  {reversed_review}")

#%% Task 4 — Adjective Extraction Chain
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

print("\n" + "=" * 60)
print("ADJECTIVE EXTRACTION DEMO")
print("=" * 60)

demo_reviews = [
    "Ahh, this movie was so bad, I even had the most perfect nap during it.",
    "The cinematography was stunning and the emotional storyline kept me glued to the screen.",
    "A dull, lifeless film with flat characters and a predictable ending.",
]

for review in demo_reviews:
    adjectives = adjective_chain.invoke({"review": review}).strip()
    print(f"\n  Review:      {review}")
    print(f"  Adjectives:  {adjectives}")

#%% Task 5 — Haiku Generation Chain (with dynamic {theme})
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

print("\n" + "=" * 60)
print("HAIKU GENERATION DEMO")
print("=" * 60)

demo_adjectives = "[stunning, emotional, glued]"
demo_themes = ["love", "space", "rain"]

for theme in demo_themes:
    haiku = haiku_chain.invoke({"adjectives": demo_adjectives, "theme": theme}).strip()
    print(f"\n  Theme: {theme} | Adjectives: {demo_adjectives}")
    print(f"  Haiku:\n    {haiku.replace(chr(10), chr(10) + '    ')}")

#%% Task 6 — Combined Pipeline: Review -> Reverse -> Adjectives -> Haiku
def generate_haiku_from_review(review, theme):
    reversed_text = reversal_chain.invoke({"review": review})
    adjectives = adjective_chain.invoke({"review": reversed_text}).strip()
    haiku = haiku_chain.invoke({"adjectives": adjectives, "theme": theme}).strip()
    return {
        "original_review": review,
        "reversed_review": reversed_text,
        "adjectives": adjectives,
        "haiku": haiku,
    }

sample_review = train_data[0]["text"][:300]

print("\n" + "=" * 60)
print("FULL PIPELINE: Review -> Reverse -> Adjectives -> Haiku")
print("=" * 60)

for theme in ["birds", "octopuses"]:
    result = generate_haiku_from_review(sample_review, theme)
    print(f"\n--- Theme: {theme} ---")
    print(f"  Original review:  {result['original_review'][:100]}...")
    print(f"  Reversed review:  {result['reversed_review'][:100]}...")
    print(f"  Adjectives:       {result['adjectives']}")
    print(f"  Haiku:\n    {result['haiku'].replace(chr(10), chr(10) + '    ')}")

# %%
