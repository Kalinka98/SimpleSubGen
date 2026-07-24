from pydantic import BaseModel


class MediaConfig(BaseModel):
    movies_path: str
    tvshows_path: str


class WhisperConfig(BaseModel):
    model: str
    device: str


class NLLBConfig(BaseModel):
    model: str


class LanguageConfig(BaseModel):
    targets: list[str]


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
