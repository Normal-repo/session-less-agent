import os
import requests
from dotenv import load_dotenv

load_dotenv()

# Allow overriding the embedding service URL via .env while keeping a simple local default.
EMBEDDING_SERVER_URL = os.getenv("EMBEDDING_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")


def check_health(timeout: int = 5) -> dict:
    """Check whether the embedding server is reachable and ready."""
    url = f"{EMBEDDING_SERVER_URL}/health"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Embedding server health check failed at {url}: {exc}"
        ) from exc


def get_embeddings(texts: str | list[str], timeout: int = 30) -> list[float] | list[list[float]]:
    """Request normalized embeddings for a single text or a batch of texts."""
    url = f"{EMBEDDING_SERVER_URL}/embed"
    try:
        response = requests.post(
            url,
            json={"texts": texts},
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Could not connect to embedding server at {EMBEDDING_SERVER_URL}. "
            "Make sure embedding_server.py is running."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            f"Embedding server request timed out after {timeout}s ({url})."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        raise RuntimeError(
            f"Embedding server returned HTTP {response.status_code}: {response.text}"
        ) from exc
    except ValueError as exc:
        raise RuntimeError("Embedding server returned invalid JSON.") from exc

    if "embeddings" not in data:
        raise RuntimeError("Embedding server response is missing 'embeddings'.")

    return data["embeddings"]
