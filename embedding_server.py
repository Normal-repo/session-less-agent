from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn

# Keep the same model and encoding behavior as before so new embeddings
# remain compatible with vectors already stored in ChromaDB.
MODEL_NAME = "BAAI/bge-m3"

# Load the model once when the server starts instead of every time main.py runs.
embedding_model = SentenceTransformer(MODEL_NAME)

app = FastAPI(title="Session-Less Agent Embedding Service")


class EmbedRequest(BaseModel):
    # Supports both a single string and a list of strings for batch encoding.
    texts: str | list[str]


@app.get("/health")
def health_check():
    """Return service status so clients can confirm the model is ready."""
    if embedding_model is None:
        raise HTTPException(status_code=503, detail="Embedding model is not loaded.")
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/embed")
def create_embeddings(request: EmbedRequest):
    """Generate normalized embeddings for a single text or a batch of texts."""
    if isinstance(request.texts, list) and len(request.texts) == 0:
        raise HTTPException(status_code=400, detail="'texts' list cannot be empty.")

    try:
        # Preserve normalize_embeddings=True to match existing cosine similarity behavior.
        vectors = embedding_model.encode(
            request.texts,
            normalize_embeddings=True,
        )
        return {"embeddings": vectors.tolist()}
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate embeddings: {exc}",
        )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
