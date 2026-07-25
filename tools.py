from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import os
from database import get_similar_chats

load_dotenv()

tavily_api_key = os.getenv("TAVILY_API_KEY")
_web_search = TavilySearch(max_results=3)

@tool
def web_search(query: str) -> str:
    """Searches the web for information using Tavily."""
    result = _web_search.invoke({"query": query})
    
    if not isinstance(result, dict) or "results" not in result:
        return str(result)
        
    formatted_results = []
    for res in result["results"]:
        title = res.get("title", "")
        url = res.get("url", "")
        content = res.get("content", "")
        formatted_results.append(f"Title: {title}\nURL: {url}\nContent: {content}")
        
    return "\n\n".join(formatted_results)


@tool
def similar_chats_search(query: str, k: int = 5) -> str:
    """If the user asks about previous conversations, past decisions, preferences, names, projects, or anything they might have said before, always search similar chats before answering."""
    similar_messages = get_similar_chats(query, k)
    
    if not similar_messages:
        return "No similar past conversations found."
        
    formatted_msgs = []
    for msg in similar_messages:
        role = msg.type.capitalize()
        if role == "Ai":
            role = "AI"
        formatted_msgs.append(f"{role}: {msg.content}")
        
    return "\n\n".join(formatted_msgs)
