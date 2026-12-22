import os
from typing import Annotated
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from database import get_similar_chats
from model import create_groq_client
from tools import web_search

load_dotenv()

tools = [web_search]

model_name = os.getenv("MODEL_NAME")
model = create_groq_client(llm_name=model_name).bind_tools(tools)


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    retrieved_memory: str


def _latest_user_query(messages: list[BaseMessage]) -> str:
    """Return the most recent human message text for semantic memory retrieval."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            return str(msg.content)
    return ""


def retrieve_memory(state: State) -> dict:
    """LangGraph RAG node: fetch relevant past messages from ChromaDB before calling the LLM."""
    query = _latest_user_query(state["messages"])
    if not query.strip():
        return {"retrieved_memory": ""}

    similar_messages = get_similar_chats(query, k=8)
    if not similar_messages:
        return {"retrieved_memory": ""}

    # Avoid repeating messages that are already in the current prompt history.
    existing = {(getattr(m, "type", ""), m.content) for m in state["messages"]}
    filtered = [
        m for m in similar_messages
        if (getattr(m, "type", ""), m.content) not in existing
    ]
    if not filtered:
        return {"retrieved_memory": ""}

    # Sort chronologically so newer user facts take precedence over older replies.
    filtered.sort(key=lambda msg: msg.additional_kwargs.get("timestamp", ""))

    lines = []
    for msg in filtered:
        role = "User" if msg.type == "human" else "Assistant"
        ts = msg.additional_kwargs.get("timestamp")
        prefix = f"[{ts}] {role}" if ts else role
        lines.append(f"{prefix}: {msg.content}")

    return {"retrieved_memory": "\n".join(lines)}


def assistant(state: State) -> dict:
    """Invoke the LLM with both recent messages and retrieved long-term memory."""
    messages = list(state["messages"])
    memory = state.get("retrieved_memory", "").strip()

    if memory:
        memory_prompt = SystemMessage(
            content=(
                "Relevant long-term memory from earlier conversations (chronological):\n"
                f"{memory}\n\n"
                "Treat any name, identity, preference, or fact given by the user in this "
                "memory as your true current context. If the user gave you a name, use "
                "that name directly as your own (never call yourself ChatGPT)."
            )
        )
        # Insert right after the main system prompt if present, otherwise at the front.
        insert_idx = 1 if messages and isinstance(messages[0], SystemMessage) else 0
        messages.insert(insert_idx, memory_prompt)

    response = model.invoke(messages)
    return {"messages": [response]}


workflow = StateGraph(State)
workflow.add_node("retrieve_memory", retrieve_memory)
workflow.add_node("assistant", assistant)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "retrieve_memory")
workflow.add_edge("retrieve_memory", "assistant")
workflow.add_conditional_edges(
    "assistant",
    tools_condition,
    {
        "tools": "tools",
        END: END,
    },
)
workflow.add_edge("tools", "assistant")

app = workflow.compile()
