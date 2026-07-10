from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_core.tools import tool

from langchain_tavily import TavilySearchResults
import os



load_dotenv()

tavily_api_key = os.getenv("TAVILY_API_KEY")


web_search = TavilySearchResults(max_results=3)




