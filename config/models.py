from pydantic import BaseModel, Field

from config.defaults import DEFAULT_TRANSLATION_BATCH_SIZE
from core.languages import Language


class MediaConfig(BaseModel):
    media_folders: list[str] = Field(min_length=1)
    scanner_interval: int = Field(gt=0)


class WhisperConfig(BaseModel):
    model: str
    device: str


class NLLBConfig(BaseModel):
    model: str
    batch_size: int = Field(default=DEFAULT_TRANSLATION_BATCH_SIZE, ge=1)


class LanguageConfig(BaseModel):
    targets: list[Language] = Field(min_length=1)
    preferred_audio_languages: list[Language]


class WorkerConfig(BaseModel):
    count: int


class DatabaseConfig(BaseModel):
    path: str


class OutputConfig(BaseModel):
    subtitle_format: str
    subtitle_suffix: str


class AppConfig(BaseModel):
    media: MediaConfig
    whisper: WhisperConfig
    languages: LanguageConfig
    nllb: NLLBConfig
    workers: WorkerConfig
    database: DatabaseConfig
    output: OutputConfig
