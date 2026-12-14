from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_dim: int = 256

    redis_url: str = ""
    database_path: Path = PROJECT_ROOT / "data" / "shelfscout.db"
    dense_index_dir: Path = PROJECT_ROOT / "data" / "index"
    embedding_model_dir: Path = Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"
    reranker_model_dir: Path = Path.home() / ".cache/shelfscout/models/ms-marco-MiniLM-L-6-v2"
    enable_dense_retrieval: bool = True
    # Frozen M8B gate: E4 lost 4.44 pp in P@1 vs E3.
    enable_reranker: bool = False
    usd_to_cny_rate: float = 7.25


settings = Settings()
