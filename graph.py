from langgraph.prebuilt import tools_condition
from model import create_groq_client
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from dotenv import load_dotenv
from typing import Annotated
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
import os
from tools import web_search,similar_chats_search


load_dotenv()

tools = [web_search,similar_chats_search]
  
model_name = os.getenv("MODEL_NAME")


model = create_groq_client(llm_name=model_name).bind_tools(tools)


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def assistant(state: State):
    response = model.invoke(state["messages"])

    return {
        "messages":[response]
    }


workflow=StateGraph(State)
workflow.add_node("assistant",assistant)
workflow.add_node('tools',ToolNode(tools))

workflow.add_edge(START,"assistant")
workflow.add_conditional_edges(
    "assistant",
    tools_condition,
    {
        "tools": "tools",
        END: END,
    },
)
workflow.add_edge("tools","assistant")

app=workflow.compile()