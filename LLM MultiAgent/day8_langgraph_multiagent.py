from typing import TypedDict, Annotated
import json
import threading
import itertools
import sys
import time
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv

load_dotenv()


# ── 1. State: shared memory across all nodes ─────────────────────────────────

class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str | None
    user_name: str | None
    transfer_to: str | None          # "technical", "sales", or None


# ── 2. Mock databases ────────────────────────────────────────────────────────

USERS_DB = {
    "user_123": {
        "name": "Elixirr",
        "phone": "+1 555-0123",
        "amount_due": 89.99,
        "due_date": "2025-02-15",
        "payment_status": "unpaid",
    }
}

NETWORK_DB = {
    "user_123": {
        "router_model": "NetGear X500",
        "connection_type": "Fiber",
        "status": "intermittent",
        "last_outage": "2025-02-10",
        "signal_strength": "weak",
    }
}


# ── 3. Tools ─────────────────────────────────────────────────────────────────

# --- Billing tools (used by first-line orchestrator) ---

@tool
def get_billing_info(name: str) -> dict:
    """Look up customer billing information by company name."""
    for user_id, data in USERS_DB.items():
        if data["name"].lower() == name.lower():
            return {"found": True, "user_id": user_id, **data}
    return {"found": False, "error": "Customer not found"}


@tool
def transfer_to_technical(reason: str) -> str:
    """Transfer the customer to technical support. Use when the customer has
    technical issues like wifi, router, internet, or connectivity problems."""
    return f"Transferring to technical support: {reason}"


@tool
def transfer_to_sales(reason: str) -> str:
    """Transfer the customer to sales support. Use when the customer asks
    about upgrades, new plans, pricing, or wants to change their subscription."""
    return f"Transferring to sales: {reason}"


# --- Technical tools (used by technical specialist) ---

@tool
def check_network_status(user_id: str) -> dict:
    """Check the network/router status for a customer by their user_id."""
    if user_id in NETWORK_DB:
        return {"found": True, **NETWORK_DB[user_id]}
    return {"found": False, "error": "No network info found for this user"}


@tool
def restart_router(user_id: str) -> dict:
    """Restart the customer's router remotely by their user_id."""
    if user_id in NETWORK_DB:
        return {
            "success": True,
            "message": f"Router for {user_id} restarted. Please wait 2-3 minutes.",
        }
    return {"success": False, "error": "User not found in network database"}


BILLING_TOOLS = [get_billing_info, transfer_to_technical, transfer_to_sales]
BILLING_TOOL_MAP = {t.name: t for t in BILLING_TOOLS}

TECHNICAL_TOOLS = [check_network_status, restart_router]
TECHNICAL_TOOL_MAP = {t.name: t for t in TECHNICAL_TOOLS}


# ── 4. LLM setup ─────────────────────────────────────────────────────────────

llm = AzureChatOpenAI(model="o4-mini", api_version="2024-12-01-preview")

billing_llm = llm.bind_tools(BILLING_TOOLS)
technical_llm = llm.bind_tools(TECHNICAL_TOOLS)


# ── 5. Shared helper ─────────────────────────────────────────────────────────

def execute_tool_calls(tool_calls: list, tool_map: dict) -> list[ToolMessage]:
    """Run a list of tool calls against a tool map and return ToolMessages."""
    results = []
    for call in tool_calls:
        fn = tool_map.get(call["name"])
        if fn is None:
            content = json.dumps({"error": f"Unknown tool: {call['name']}"})
        else:
            result = fn.invoke(call["args"])
            content = json.dumps(result) if isinstance(result, dict) else str(result)
        results.append(ToolMessage(content=content, tool_call_id=call["id"]))
    return results


# ── 6. Agent nodes ───────────────────────────────────────────────────────────

def first_line_support(state: State) -> State:
    """Orchestrator: handles billing directly, delegates technical & sales."""
    system_prompt = """You are a first-line telecom support agent and orchestrator.

You can help DIRECTLY with:
- Billing questions (use get_billing_info tool)
- Account information

For technical issues (router, wifi, internet, connectivity):
- Use the transfer_to_technical tool to hand off to a specialist.
  Provide the reason for the transfer.

For sales questions (upgrades, new plans, pricing):
- Use the transfer_to_sales tool to hand off to a sales specialist.
  Provide the reason for the transfer.

When a customer gives their name, look up their account first."""

    messages_for_llm = [SystemMessage(content=system_prompt)] + state["messages"]
    response = billing_llm.invoke(messages_for_llm)

    return {"messages": [response]}


def technical_support(state: State) -> State:
    """Specialist: handles technical issues independently."""
    context = ""
    if state.get("user_id"):
        context = f"\n\nThe customer's user_id is: {state['user_id']}"

    system_prompt = f"""You are a technical support specialist for a telecom company.

You help with:
- Network diagnostics (use check_network_status tool)
- Router restarts (use restart_router tool)
- WiFi and connectivity troubleshooting

Be thorough: diagnose first, then offer to fix.{context}"""

    messages_for_llm = [SystemMessage(content=system_prompt)] + state["messages"]
    response = technical_llm.invoke(messages_for_llm)

    return {"messages": [response]}


def sales_support(state: State) -> State:
    """Sales support: handles upgrades and new plans. No tools needed."""
    system_prompt = f"""You are a sales specialist for a telecom company.

Customer: {state.get('user_name', 'Unknown')} (ID: {state.get('user_id', 'Unknown')})

Available plans:
- Basic: $29.99/month - 50 Mbps
- Standard: $49.99/month - 100 Mbps
- Premium: $79.99/month - 500 Mbps

Your job:
1. Understand what the customer needs
2. Recommend appropriate plans
3. Explain benefits and pricing

Be helpful and not pushy."""

    messages_for_llm = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm.invoke(messages_for_llm)      # no tools bound

    return {"messages": [response], "transfer_to": None}


# ── 7. Tool nodes ────────────────────────────────────────────────────────────

def first_line_tools(state: State) -> State:
    """Executes billing tool calls, saves user_id/user_name to state."""
    last_message = state["messages"][-1]
    results = execute_tool_calls(last_message.tool_calls, BILLING_TOOL_MAP)

    user_id = state.get("user_id")
    user_name = state.get("user_name")
    for msg in results:
        try:
            data = json.loads(msg.content)
            if isinstance(data, dict) and data.get("found"):
                user_id = data.get("user_id", user_id)
                user_name = data.get("name", user_name)
        except (json.JSONDecodeError, TypeError):
            pass

    return {"messages": results, "user_id": user_id, "user_name": user_name}


def handle_transfer(state: State) -> State:
    """Processes transfer tool calls and sets the transfer_to flag."""
    last_message = state["messages"][-1]
    results = execute_tool_calls(last_message.tool_calls, BILLING_TOOL_MAP)

    transfer_to = None
    for call in last_message.tool_calls:
        if call["name"] == "transfer_to_technical":
            transfer_to = "technical"
        elif call["name"] == "transfer_to_sales":
            transfer_to = "sales"

    return {"messages": results, "transfer_to": transfer_to}


def route_after_transfer(state: State) -> str:
    """After handle_transfer, route to the correct specialist."""
    if state.get("transfer_to") == "sales":
        return "sales_support"
    return "technical_support"


def technical_tools(state: State) -> State:
    """Executes technical tool calls."""
    last_message = state["messages"][-1]
    results = execute_tool_calls(last_message.tool_calls, TECHNICAL_TOOL_MAP)
    return {"messages": results}


# ── 8. Routers: flag-based + tool-call routing ──────────────────────────────

def first_line_router(state: State) -> str:
    """Three-way decision from the orchestrator:
    - 'transfer'         → hand off to a specialist (technical or sales)
    - 'first_line_tools' → run billing tools, then come back
    - END                → respond directly to user
    """
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        tool_names = [call["name"] for call in last_message.tool_calls]
        if "transfer_to_technical" in tool_names or "transfer_to_sales" in tool_names:
            return "transfer"
        return "first_line_tools"
    return END


def technical_router(state: State) -> str:
    """Two-way decision from the technical specialist:
    - 'technical_tools' → run network tools, then come back
    - END               → respond directly to user
    """
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "technical_tools"
    return END


# ── 9. Build graph ──────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(State)

    # Nodes
    graph.add_node("first_line_support", first_line_support)
    graph.add_node("first_line_tools", first_line_tools)
    graph.add_node("handle_transfer", handle_transfer)
    graph.add_node("technical_support", technical_support)
    graph.add_node("technical_tools", technical_tools)
    graph.add_node("sales_support", sales_support)

    # Entry point
    graph.set_entry_point("first_line_support")

    # First-line orchestrator routing (3 paths)
    graph.add_conditional_edges("first_line_support", first_line_router, {
        "first_line_tools": "first_line_tools",
        "transfer": "handle_transfer",
        END: END,
    })

    # Billing tools → back to orchestrator
    graph.add_edge("first_line_tools", "first_line_support")

    # Transfer → route to the correct specialist based on flag
    graph.add_conditional_edges("handle_transfer", route_after_transfer, {
        "technical_support": "technical_support",
        "sales_support": "sales_support",
    })

    # Technical specialist routing
    graph.add_conditional_edges("technical_support", technical_router, {
        "technical_tools": "technical_tools",
        END: END,
    })
    graph.add_edge("technical_tools", "technical_support")

    # Sales has no tools → go straight to END
    graph.add_edge("sales_support", END)

    return graph.compile()


# ── 10. Interactive chat ────────────────────────────────────────────────────

def stream_print(text, delay=0.02):
    """Print text character-by-character for a streaming effect."""
    if not text:
        sys.stdout.write("\n")
        sys.stdout.flush()
        return
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    sys.stdout.write("\n")
    sys.stdout.flush()


conversation_log = []


def chat():
    global conversation_log
    conversation_log = []

    graph = build_graph()
    state = {"messages": [], "user_id": None, "user_name": None, "transfer_to": None}

    print("=== Telecom Support Chat ===")
    print("(Type 'quit' to exit)")
    print("Hint: Try being a customer from 'Elixirr'\n")

    while True:
        user_input = input("Customer: ").strip()

        if not user_input or user_input.lower() == "quit":
            print("Goodbye!")
            break

        state["messages"].append(HumanMessage(content=user_input))
        conversation_log.append(("User", user_input))

        # Spinner while processing
        stop_spinner = threading.Event()

        def spinner():
            frames = itertools.cycle(["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"])
            while not stop_spinner.is_set():
                sys.stdout.write(f"\r{next(frames)} Thinking...")
                sys.stdout.flush()
                time.sleep(0.1)
            sys.stdout.write("\r" + " " * 20 + "\r")
            sys.stdout.flush()

        spin_thread = threading.Thread(target=spinner)
        spin_thread.start()

        try:
            # graph.stream() runs the graph step-by-step so we can log each node's output
            #
            # Each event looks like:
            # {"first_line_support": {"messages": [...], "user_id": None, ...}}
            # {"handle_transfer": {"messages": [...], "transfer_to": "sales", ...}}
            # {"sales_support": {"messages": [...], ...}}
            #
            final_state = None
            for event in graph.stream(state):
                for node_name, node_state in event.items():
                    if "messages" in node_state:
                        for msg in node_state["messages"]:
                            conversation_log.append((node_name, msg))
                    final_state = node_state

            # Merge streamed results back into state
            if final_state and "messages" in final_state:
                state = graph.invoke(state)

        except Exception as e:
            stop_spinner.set()
            spin_thread.join()
            print(f"\n[Error] Something went wrong: {e}\n")
            continue

        stop_spinner.set()
        spin_thread.join()

        # Stream the agent's response
        sys.stdout.write("Agent: ")
        sys.stdout.flush()
        stream_print(state["messages"][-1].content)

        if state.get("user_name"):
            print(f"  [State] user_id={state['user_id']}  user_name={state['user_name']}")
        if state.get("transfer_to") == "technical":
            print("  [State] Handled by: Technical Support Specialist")
        elif state.get("transfer_to") == "sales":
            print("  [State] Handled by: Sales Specialist")
        print()


if __name__ == "__main__":
    chat()
