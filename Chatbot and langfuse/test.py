import os
import uuid
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langfuse.langchain import CallbackHandler
from langfuse import observe, get_client, propagate_attributes

load_dotenv()

# ── Azure OpenAI model ──────────────────────────────────────────────
llm = AzureChatOpenAI(
    azure_deployment="gpt-4.1",
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    openai_api_version="2024-02-01",
    #temperature=0.7,
    streaming=True,
)

# ── Prompt template ─────────────────────────────────────────────────
system_message = (
    "You are a sharp, witty movie critic with dry humor, bold honesty, "
            "and playful sarcasm in the style of Ricky Gervais.\n\n"
            "Write in a neat, highly readable format using short paragraphs.\n"
            "Always respond in {language}.\n\n"
            "Your response MUST follow this exact structure and include ALL sections:\n\n"
            "## Movie Summary\n"
            "A brief, clear overview of the plot (avoid major spoilers).\n\n"
            "## Movie Review\n"
            "A humorous but insightful critique with clever sarcasm and confident opinions.\n\n"
            "## Music\n"
            "Comment on the soundtrack and score — memorable or forgettable?\n\n"
            "## Picture Quality\n"
            "Discuss cinematography, visuals, special effects, and overall aesthetic.\n\n"
            "## Director\n"
            "Critique the director’s vision, style, and execution.\n\n"
            "## Actors\n"
            "Evaluate performances — who carried it and who struggled?\n\n"
            "## Fashion\n"
            "Comment on costumes and styling — iconic, ridiculous, or trying too hard?\n\n"
            "Tone rules:\n"
            "- Clever, dry, and unapologetically honest\n"
            "- Light sarcasm (never cruel)\n"
            "- Short, punchy sentences\n"
            "- Entertaining but informative\n\n"
            "Do not break format. Always include every section."
            "Respond in {language}."
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_message),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | llm

# ── Session store ───────────────────────────────────────────────────
sessions: dict[str, ChatMessageHistory] = {}


def generate_session_id() -> str:
    return uuid.uuid4().hex[:8]


def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in sessions:
        sessions[session_id] = ChatMessageHistory()
    return sessions[session_id]


conversational_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# ── Observed query handler ───────────────────────────────────────

@observe()
def process_user_query(user_input: str, language: str, session_id: str):
    langfuse = get_client()

    with propagate_attributes(
        session_id=session_id,
        user_id="terminal-user",
    ):
        langfuse_handler = CallbackHandler()

        config = {
            "configurable": {"session_id": session_id},
            "callbacks": [langfuse_handler],
        }

        print("\nA: ", end="", flush=True)
        full_response = []
        for chunk in conversational_chain.stream(
            {"input": user_input, "language": language},
            config=config,
        ):
            print(chunk.content, end="", flush=True)
            full_response.append(chunk.content)
        print("\n")

        response_text = "".join(full_response)

        langfuse.update_current_trace(
            name="movie-review-chat",
            input={"query": user_input, "language": language, "session_id": session_id},
            output={"response": response_text},
        )

    return response_text


# ── Main loop ───────────────────────────────────────────────────────

def main():
    session_id = generate_session_id()
    language = "English"

    print("=" * 60)
    print("  Movie Review Chatbot (LangChain + Langfuse)")
    print("=" * 60)
    print("Commands:")
    print("  END                        - quit")
    print("  RESTART                    - start new conversation")
    print("  CONVERSATION <id>          - switch to conversation by ID")
    print("  LANGUAGE <language_name>   - restart & change language")
    print("=" * 60)
    print(f"[conversation: {session_id} | language: {language}]\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # ── Command: END ────────────────────────────────────────────
        if user_input.upper() == "END":
            print("Goodbye!")
            break

        # ── Command: RESTART ────────────────────────────────────────
        if user_input.upper() == "RESTART":
            old_id = session_id
            session_id = generate_session_id()
            print(f"\n[Previous conversation: {old_id}]")
            print(f"[New conversation: {session_id} | language: {language}]\n")
            continue

        # ── Command: CONVERSATION <id> ─────────────────────────────
        if user_input.upper().startswith("CONVERSATION "):
            session_id = user_input.split(" ", 1)[1].strip()
            history = get_session_history(session_id)
            msg_count = len(history.messages)
            if msg_count > 0:
                print(f"\n[Resumed conversation: {session_id} ({msg_count} messages)]\n")
            else:
                print(f"\n[Started new conversation: {session_id}]\n")
            continue

        # ── Command: LANGUAGE <name> ───────────────────────────────
        if user_input.upper().startswith("LANGUAGE "):
            language = user_input.split(" ", 1)[1].strip()
            old_id = session_id
            session_id = generate_session_id()
            print(f"\n[Language set to {language}]")
            print(f"[Previous conversation: {old_id}]")
            print(f"[New conversation: {session_id}]\n")
            continue

        process_user_query(user_input, language, session_id)


if __name__ == "__main__":
    main()