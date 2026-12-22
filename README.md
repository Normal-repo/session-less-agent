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

- `start.py`: Single-command launcher that starts `embedding_server.py`, waits for `/health`, launches the Streamlit UI (or CLI with `--cli`), and stops everything cleanly on exit.
- `embedding_server.py`: FastAPI service that loads the `BAAI/bge-m3` `SentenceTransformer` model once at startup and exposes `/health` and `/embed` endpoints.
- `embedding_client.py`: Simple HTTP client used by the agent and database layer to check service health and request embeddings from `embedding_server.py`.
- `frontend/app.py`: Streamlit web chat UI with embedding server health status, semantic memory search, and persistent chat history.
- `main.py`: The entry point for the interactive CLI chat loop. Checks the embedding service health at startup, retrieves recent context, and invokes the agent graph.
- `graph.py`: Defines the LangGraph workflow (`StateGraph`) with a `retrieve_memory` RAG node, `assistant` node, and conditional `web_search` tool execution.
- `database.py`: Manages SQLite and ChromaDB connections. Calls `embedding_client.py` to generate vectors when saving messages or searching similar chats.
- `model.py`: Initializes the Groq LLM client.
- `tools.py`: Configures the Tavily Web Search tool available to the agent.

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
   MODEL_NAME=openai/gpt-oss-120b
   TAVILY_API_KEY=your_tavily_api_key_here
   # Optional (defaults to http://127.0.0.1:8000)
   EMBEDDING_SERVER_URL=http://127.0.0.1:8000
   ```

## Usage

### Quick Start (Single Command)

Start both the embedding server and the Streamlit UI with one command:
```bash
python start.py
```

Or launch the embedding server + terminal CLI instead:
```bash
python start.py --cli
```

Press `Ctrl+C` (or type `exit` in `--cli` mode) to stop all started services cleanly.

### Running Services Separately (Two Terminals)

If you want the embedding model to stay loaded in the background while you restart `main.py` or Streamlit repeatedly, run them in two separate terminals:

1. **Terminal 1 — Start the embedding server**:
   ```bash
   python embedding_server.py
   ```
   *(Or `uvicorn embedding_server:app --host 127.0.0.1 --port 8000`)*

   Wait until the server finishes loading `BAAI/bge-m3` and logs that Uvicorn is running on `http://127.0.0.1:8000`.

2. **Terminal 2 — Run the CLI agent or the Streamlit frontend**:

   **Option A: CLI agent**:
   ```bash
   python main.py
   ```

   **Option B: Streamlit web UI** (run from the project root):
   ```bash
   streamlit run frontend/app.py
   ```

- Type your message and hit Enter (type `exit` to quit the CLI).
- You can restart `main.py` or the Streamlit UI as many times as needed without reloading the embedding model.
- The agent automatically retrieves recent context from SQLite and can use web search or semantic history search (`ChromaDB`) when needed.
