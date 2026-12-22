import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
import requests

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
EMBEDDING_SERVER_URL = os.getenv("EMBEDDING_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")


def is_embedding_server_ready() -> bool:
    """Return True if the embedding server /health endpoint responds with HTTP 200."""
    try:
        response = requests.get(f"{EMBEDDING_SERVER_URL}/health", timeout=2)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def wait_for_embedding_server(proc: subprocess.Popen, timeout: int = 120) -> None:
    """Wait until the embedding server is healthy or exit if the process crashes."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Embedding server exited unexpectedly with code {proc.returncode}."
            )
        if is_embedding_server_ready():
            return
        time.sleep(1)

    raise TimeoutError(f"Embedding server did not become ready within {timeout}s.")


def stop_process(proc: subprocess.Popen | None, name: str) -> None:
    """Gracefully terminate a child process if it is still running."""
    if proc is None or proc.poll() is not None:
        return
    print(f"Stopping {name}...")
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start the embedding server and either the Streamlit UI or CLI agent."
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Launch the terminal CLI (main.py) instead of the Streamlit frontend.",
    )
    args = parser.parse_args()

    embedding_proc = None
    app_proc = None

    try:
        if is_embedding_server_ready():
            print(f"Embedding server already running at {EMBEDDING_SERVER_URL}.")
        else:
            print("Starting embedding server (loading BAAI/bge-m3)...")
            embedding_proc = subprocess.Popen(
                [sys.executable, "-u", "embedding_server.py"],
                cwd=ROOT_DIR,
            )
            wait_for_embedding_server(embedding_proc)
            print(f"Embedding server ready at {EMBEDDING_SERVER_URL}.")

        if args.cli:
            print("Starting CLI agent (main.py)...")
            app_proc = subprocess.Popen(
                [sys.executable, "-u", "main.py"],
                cwd=ROOT_DIR,
            )
        else:
            print("Starting Streamlit frontend (frontend/app.py)...")
            app_proc = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", "frontend/app.py"],
                cwd=ROOT_DIR,
            )

        return app_proc.wait()

    except KeyboardInterrupt:
        print("\nShutting down services...")
        return 0
    finally:
        stop_process(app_proc, "frontend/CLI")
        stop_process(embedding_proc, "embedding server")


if __name__ == "__main__":
    raise SystemExit(main())
