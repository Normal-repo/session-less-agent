from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import os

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
