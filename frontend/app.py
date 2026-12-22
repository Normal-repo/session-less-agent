import sys
from pathlib import Path
import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage

# Add the project root to sys.path so frontend/app.py can import root modules directly.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database import get_recent_context, get_similar_chats
from embedding_client import check_health
from graph import app as agent_app
from main import SYSTEM_PROMPT, save_turn_async


st.set_page_config(
    page_title="Session-Less AI Agent",
    page_icon="💬",
    layout="centered",
)


def load_initial_messages(limit: int = 10) -> list[dict]:
    """Load recent chat history from SQLite into Streamlit's display format."""
    history = get_recent_context(limit=limit)
    messages = []
    for msg in history:
        role = "user" if msg.type == "human" else "assistant"
        messages.append({"role": role, "content": msg.content})
    return messages


def extract_tool_names(messages: list) -> list[str]:
    """Collect unique tool names called during the current graph run."""
    names = []
    for msg in messages:
        for tool_call in getattr(msg, "tool_calls", []) or []:
            name = tool_call.get("name")
            if name and name not in names:
                names.append(name)
    return names


st.title("💬 Session-Less AI Agent")
st.caption("LangGraph + Groq + SQLite + ChromaDB (via FastAPI Embedding Service)")

with st.sidebar:
    st.header("Service Status")
    try:
        health = check_health()
        st.success(f"Embedding server online ({health.get('model', 'unknown')})")
    except Exception as exc:
        st.error(f"Embedding server offline: {exc}")
        st.code("python embedding_server.py", language="powershell")

    if st.button("Refresh Status"):
        st.rerun()

    st.divider()
    st.header("Memory Settings")
    context_limit = st.slider(
        "Recent messages sent as context",
        min_value=1,
        max_value=20,
        value=5,
    )

    if st.button("Reload History from DB"):
        st.session_state.messages = load_initial_messages(limit=10)
        st.rerun()

    if st.button("Clear Chat Window"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.header("Search Past Memory (RAG)")
    rag_query = st.text_input("Query ChromaDB")
    if st.button("Search Memory") and rag_query.strip():
        matches = get_similar_chats(rag_query.strip(), k=5)
        if not matches:
            st.info("No matching memories found.")
        else:
            for match in matches:
                ts = match.additional_kwargs.get("timestamp", "")
                role_label = "User" if match.type == "human" else "AI"
                header = f"[{ts}] {role_label}" if ts else role_label
                st.markdown(f"**{header}:** {match.content}")


if "messages" not in st.session_state:
    st.session_state.messages = load_initial_messages(limit=10)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                history = get_recent_context(limit=context_limit)
                result = agent_app.invoke({
                    "messages": [
                        SystemMessage(content=SYSTEM_PROMPT),
                        *history,
                        HumanMessage(content=prompt),
                    ]
                })
                last_message = result["messages"][-1]
                reply = last_message.content
                tools_used = extract_tool_names(result["messages"])
                retrieved_memory = result.get("retrieved_memory", "").strip()

                st.markdown(reply)
                if tools_used:
                    st.caption(f"Tools used: {', '.join(tools_used)}")
                if retrieved_memory:
                    with st.expander("Retrieved long-term memory (RAG)"):
                        st.text(retrieved_memory)

                st.session_state.messages.append({"role": "assistant", "content": reply})
                save_turn_async(prompt, reply)
            except Exception as exc:
                st.error(f"Error: {exc}")
