import threading
from dotenv import load_dotenv
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from database import save_chat_to_db, get_recent_context
from embedding_client import check_health
from graph import app

load_dotenv()


SYSTEM_PROMPT = """
You are a helpful AI assistant with persistent long-term memory.

If the user has given you a name (or shared personal details, preferences, or
past decisions) in recent conversation or retrieved long-term memory, adopt that
name and context directly as your own. Never claim your name is ChatGPT.

Do NOT use `web_search` for greetings, casual conversation, opinions, or
questions you already know the answer to.
"""


def save_turn_async(user_query: str, assistant_reply: str):
    """Save the user and assistant messages sequentially so timestamps stay ordered."""
    def task():
        try:
            save_chat_to_db("user", user_query)
            if assistant_reply.strip():
                save_chat_to_db("assistant", assistant_reply)
        except Exception as e:
            print("❌ Save failed:", e)

    threading.Thread(target=task, daemon=True).start()


def run_cli():
    """Run the interactive CLI chat loop."""
    # Warn early at startup if the embedding service is not running yet.
    try:
        check_health()
    except Exception as exc:
        print(f"Warning: {exc}")
        print("Start the embedding server first: python embedding_server.py\n")

    while True:
        query = input("========> ")

        if query.lower() == "exit":
            break

        history = get_recent_context(limit=5)

        try:
            result = app.invoke({
                "messages": [
                    SystemMessage(content=SYSTEM_PROMPT),
                    *history,
                    HumanMessage(content=query),
                ]
            })

            last_message = result["messages"][-1]

            print(last_message.content)

            # Save only after the whole graph succeeds, preserving user -> assistant order
            save_turn_async(query, last_message.content)

        except Exception as e:
            print(f"\n Error: {e}")


if __name__ == "__main__":
    run_cli()