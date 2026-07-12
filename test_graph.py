from graph import app
from langchain_core.messages import HumanMessage, SystemMessage

history = []
query = "What is the weather in London?"

result = app.invoke({
    "messages": [
        SystemMessage(
        content="""
            You are a helpful AI assistant.

            Use tools only when they are necessary to answer the user's question.

            Do NOT use the web search tool for greetings, casual conversation, opinions, or questions you already know the answer to.

            If you can answer from your own knowledge, answer directly.
            """
        ),
        *history,
        HumanMessage(content=query),
    ]
})

print("Messages Trace:")
for msg in result["messages"]:
    print(f"[{msg.__class__.__name__}] {msg.content}")
    if hasattr(msg, "tool_calls"):
        print("  Tool Calls:", msg.tool_calls)
