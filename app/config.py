"""Central configuration, read from environment variables (see .env.example)."""
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "data")))
    embedder: str = os.getenv("EMBEDDER", "auto")  # auto | sentence-transformers | hashing
    embed_model: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))      # characters
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    llm_model: str = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "20"))
