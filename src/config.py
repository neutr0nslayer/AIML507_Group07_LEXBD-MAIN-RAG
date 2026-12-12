from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class PathsConfig(BaseModel):
    law_dir: Path = Path("LAW")
    processed_dir: Path = Path("data/processed")
    sample_policies_dir: Path = Path("data/sample_policies")
    eval_benchmark_dir: Path = Path("data/eval_benchmark")
    chroma_dir: Path = Path("storage/chroma_db")
    bm25_dir: Path = Path("storage/bm25_index")
    uploads_dir: Path = Path("storage/uploads")
    runs_dir: Path = Path("storage/runs")


class CorpusConfig(BaseModel):
    bla_2006_pdf: str = "Bangladesh-Labour-Act-2006_English-Upto-2018.pdf"
    blr_2015_pdf: str = "bangladesh_labor_rules_2015_english_version_15-09-2015-1.pdf"
    amendment_2026_pdf: str = "Bangladesh Labour (Amendment) Act, 2026.pdf"
    chroma_collection: str = "bd_labor_law_v1"


class ChunkingConfig(BaseModel):
    target_tokens: int = 500
    max_tokens: int = 600
    overlap_tokens: int = 60


class LLMConfig(BaseModel):
    model: str = "deepseek-chat"
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_seconds: int = 120
    max_retries: int = 3
    agent_models: dict[str, str | None] = Field(default_factory=dict)

    def model_for(self, role: str) -> str:
        """Return the model configured for a specific agent/component, falling back to `model`."""
        override = self.agent_models.get(role)
        return override.strip() if isinstance(override, str) and override.strip() else self.model


class EmbeddingsConfig(BaseModel):
    model_name: str = "BAAI/bge-m3"
    batch_size: int = 16
    normalize_embeddings: bool = True


class RerankerConfig(BaseModel):
    enabled: bool = False
    model_name: str = "BAAI/bge-reranker-v2-m3"
    top_n: int = 10


class RetrievalConfig(BaseModel):
    bm25_top_k: int = 15
    dense_top_k: int = 15
    rrf_k: int = 60
    merged_top_k: int = 12
    enable_parent_expansion: bool = True
    enable_amendment_linking: bool = True


class MainRagConfig(BaseModel):
    adaptive_filter_mode: str = "logprobs"
    alpha: float = 0.5
    min_k: int = 2
    max_k: int = 8
    relevance_floor: float = -1.5
    max_iterations: int = 2


class AppInfoConfig(BaseModel):
    name: str = "BD-L-MAIN-RAG"
    version: str = "0.1.0"
    disclaimer: str = ""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Secrets & runtime env overrides
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL")
    chroma_mode: str = Field(default="local", alias="CHROMA_MODE")
    chroma_host: str = Field(default="chromadb", alias="CHROMA_HOST")
    chroma_port: int = Field(default=8000, alias="CHROMA_PORT")
    embedding_device: str = Field(default="cuda", alias="EMBEDDING_DEVICE")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Structured YAML-backed configs
    app: AppInfoConfig = Field(default_factory=AppInfoConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    main_rag: MainRagConfig = Field(default_factory=MainRagConfig)

    def resolve_path(self, rel_or_abs: Path | str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else PROJECT_ROOT / p


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def get_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> Settings:
    yaml_data = _load_yaml(config_path)
    return Settings(**yaml_data)
