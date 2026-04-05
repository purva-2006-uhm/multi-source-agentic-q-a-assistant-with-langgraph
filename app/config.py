from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_local_env_file() -> None:
    env_file = _REPO_ROOT / ".env"
    if not env_file.exists():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        if key:
            os.environ.setdefault(key, value)


_load_local_env_file()


def _get_env(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default

    value = value.strip()
    return value if value else default


def get_repo_root() -> Path:
    return Path(_get_env("APP_ROOT", str(_REPO_ROOT)))


def get_data_dir() -> Path:
    return Path(_get_env("DATA_DIR", str(get_repo_root() / "data")))


def get_sql_db_path() -> Path:
    return Path(_get_env("SQL_DB_PATH", str(get_data_dir() / "sql" / "northwind.db")))


def get_pdf_dir() -> Path:
    return Path(_get_env("PDF_DIR", str(get_data_dir() / "rag" / "pdfs")))


def get_chroma_db_dir() -> Path:
    return Path(_get_env("CHROMA_DB_PATH", str(get_data_dir() / "rag" / "chroma_db")))


def get_memory_db_path() -> Path:
    return Path(_get_env("MEMORY_DB_PATH", str(get_repo_root() / "memory.db")))


def get_sessions_db_path() -> Path:
    return Path(_get_env("SESSIONS_DB_PATH", str(get_repo_root() / "sessions.db")))


def get_mcp_server_host() -> str:
    return _get_env("MCP_SERVER_HOST", "127.0.0.1")


def get_mcp_server_port() -> int:
    return int(_get_env("MCP_SERVER_PORT", "3333"))


def get_mcp_server_url() -> str:
    default_url = f"http://{get_mcp_server_host()}:{get_mcp_server_port()}/mcp"
    return _get_env("MCP_SERVER_URL", default_url)


def get_embedding_model() -> str:
    return _get_env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def get_ollama_base_url() -> str | None:
    value = os.getenv("OLLAMA_BASE_URL")
    if value is None:
        return None

    value = value.strip()
    return value if value else None


def ollama_kwargs(model_env: str, default_model: str, temperature: float = 0.0) -> dict:
    kwargs = {
        "model": _get_env(model_env, default_model),
        "temperature": temperature,
    }

    base_url = get_ollama_base_url()
    if base_url:
        kwargs["base_url"] = base_url

    return kwargs
