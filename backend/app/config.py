from __future__ import annotations

from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_EN_DB = PROJECT_ROOT / "data" / "shelfscout.db"
_ZH_DB = PROJECT_ROOT / "data" / "shelfscout_zh.db"
_EN_INDEX = PROJECT_ROOT / "data" / "index"
_ZH_INDEX = PROJECT_ROOT / "data" / "index_zh"
_EN_MODEL = Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"
_ZH_MODEL = Path.home() / ".cache/shelfscout/models/bge-m3-onnx-int8"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    catalog_locale: Literal["en", "zh"] = "en"

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_dim: int = 256

    redis_url: str = ""
    database_path: Path | None = None
    dense_index_dir: Path | None = None
    embedding_model_dir: Path | None = None
    reranker_model_dir: Path = Path.home() / ".cache/shelfscout/models/ms-marco-MiniLM-L-6-v2"
    enable_dense_retrieval: bool = True
    # Frozen M8B gate: E4 lost 4.44 pp in P@1 vs E3.
    enable_reranker: bool = False
    # Lightweight stateless ~400-token LLM listwise filter + reranker for ZH catalog search.
    enable_llm_rerank: bool = True
    usd_to_cny_rate: float = 7.25

    def model_post_init(self, __context) -> None:
        is_zh = self.catalog_locale == "zh"
        if self.database_path is not None and not self.database_path.is_absolute():
            self.database_path = PROJECT_ROOT / self.database_path
        if self.dense_index_dir is not None and not self.dense_index_dir.is_absolute():
            self.dense_index_dir = PROJECT_ROOT / self.dense_index_dir
        if self.database_path is None or (is_zh and self.database_path.resolve() == _EN_DB.resolve()):
            self.database_path = _ZH_DB if is_zh else _EN_DB
        if self.dense_index_dir is None or (is_zh and self.dense_index_dir.resolve() == _EN_INDEX.resolve()):
            self.dense_index_dir = _ZH_INDEX if is_zh else _EN_INDEX
        if self.embedding_model_dir is None or (is_zh and self.embedding_model_dir == _EN_MODEL):
            self.embedding_model_dir = _ZH_MODEL if is_zh else _EN_MODEL

    @property
    def currency(self) -> Literal["USD", "CNY"]:
        return "CNY" if self.catalog_locale == "zh" else "USD"


settings = Settings()
