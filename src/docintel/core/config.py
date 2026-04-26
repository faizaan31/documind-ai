from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="DocuMind AI")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    api_key: str = Field(default="dev-api-key")

    openai_api_key: str = Field(default="")
    openai_chat_model: str = Field(default="gpt-4o-mini")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    chroma_host: str = Field(default="localhost")
    chroma_port: int = Field(default=8001)
    chroma_collection_name: str = Field(default="documind_ai")

    data_dir: Path = Field(default=Path("./data"))
    upload_dir: Path = Field(default=Path("./data/uploads"))
    metadata_db_path: Path = Field(default=Path("./data/metadata.json"))

    max_upload_size: int = Field(default=10 * 1024 * 1024)
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)
    default_top_k: int = Field(default=5)
    similarity_threshold: float = Field(default=0.2)

    @property
    def is_dev(self) -> bool:
        return self.app_env.lower() == "development"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.metadata_db_path.parent.mkdir(parents=True, exist_ok=True)
    if not settings.metadata_db_path.exists():
        settings.metadata_db_path.write_text("{}", encoding="utf-8")
    return settings
