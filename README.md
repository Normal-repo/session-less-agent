# Session-Less Agent

A session-less conversational AI agent built with **LangChain**, **LangGraph**, and **Groq**. It features a persistent memory system using **SQLite** for relational chat history and **ChromaDB** for vector-based semantic search. The agent can also browse the web for real-time information using **Tavily Search**.

## Features

- **LangGraph Architecture**: Uses a state graph to manage the conversation flow between the LLM and the tools.
- **Groq LLM Integration**: Powered by fast inference models via `ChatGroq`.
- **Persistent Memory**: 
  - **SQLite**: Stores complete chat history (`jarvis_chats.db`) for immediate context retrieval.
  - **ChromaDB**: Stores semantic embeddings (`jarvis_memory/`) using the `BAAI/bge-m3` model for vector search and long-term memory.
- **Asynchronous Saving**: Chat messages and their embeddings are saved in the background without blocking the conversation flow.
- **Web Search Tool**: Integrated with Tavily Search to provide up-to-date answers.

## Project Structure

- `main.py`: The entry point for the interactive CLI chat loop. Handles user input, memory retrieval, and invoking the agent graph.
- `graph.py`: Defines the LangGraph workflow (`StateGraph`), setting up the assistant node, tool execution node, and conditional routing.
- `database.py`: Manages SQLite and ChromaDB connections. Includes functions to save messages, generate embeddings, and retrieve recent chat context.
- `embedding.py`: Uses `SentenceTransformer` (`BAAI/bge-m3`) to generate embeddings for chat messages.
- `model.py`: Initializes the Groq LLM client.
- `tools.py`: Configures the external tools available to the agent (e.g., Tavily Web Search).

## Prerequisites

- Python 3.9+
- [Groq API Key](https://console.groq.com/)
- [Tavily API Key](https://tavily.com/)

## Setup

1. **Clone the repository** (if applicable) and navigate to the project directory.

2. **Create a virtual environment** and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   # Install dependencies (e.g., pip install -r requirements.txt)
   # Make sure you have langchain, langgraph, chromadb, sqlalchemy, sentence-transformers, langchain-groq, etc.
   ```

3. **Configure Environment Variables**:
   Create a `.env` file in the root directory and add your API keys and preferred model name:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   MODEL_NAME=llama3-groq-70b-8192-tool-use-preview
   TAVILY_API_KEY=your_tavily_api_key_here
   ```

## Usage

Run the agent via the interactive CLI:

```bash
python main.py
```

- Type your message and hit Enter. 
- Type `exit` to quit the session.
- The agent will automatically retrieve the recent context from the database and can utilize web search if needed to answer your query.
