import threading
from model import create_groq_client
from embedding import get_embeddings
from dotenv import load_dotenv
from database import save_chat_to_db,get_recent_context
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from graph import app

load_dotenv()


def save_async(role, content):
    def task():
        try:
            save_chat_to_db(role, content)
        except Exception as e:
            print("❌ Save failed:", e)

    threading.Thread(target=task, daemon=True).start()


while True:
    query = input("========>  ")

    if query.lower() == "exit":
        break


    save_async("user", query)
    history=get_recent_context()
    
    result = app.invoke({
        "messages": [
            SystemMessage(content="You are a helpful assistant."),
            *history,
            HumanMessage(content=query),
        ]
    })
    
    last_message = result["messages"][-1]
    print(last_message.content)
    
    save_async("assistant", last_message.content)