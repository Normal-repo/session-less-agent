import threading
from dotenv import load_dotenv
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from database import save_chat_to_db, get_recent_context
from graph import app

load_dotenv()


SYSTEM_PROMPT = """
You are a helpful AI assistant.

Use tools only when they are necessary to answer the user's question.

Do NOT use the web search tool for greetings, casual conversation,
opinions, or questions you already know the answer to.

If you can answer from your own knowledge, answer directly.
"""


def save_async(role, content):
    def task():
        try:
            save_chat_to_db(role, content)
        except Exception as e:
            print(f"❌ Save failed ({role}):", e)

    threading.Thread(target=task, daemon=True).start()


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

        # Save only after the whole graph succeeds
        save_async("user", query)

        # Save only the final assistant response
        if last_message.content.strip():
            save_async("assistant", last_message.content)

    except Exception as e:
        print(f"\n❌ Error: {e}")