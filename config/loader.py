import os

from dotenv import load_dotenv

from config.defaults import (
    DEFAULT_DATABASE_PATH,
    DEFAULT_MOVIES_PATH,
    DEFAULT_SUBTITLE_FORMAT,
    DEFAULT_SUBTITLE_SUFFIX,
    DEFAULT_TARGET_LANGUAGES,
    DEFAULT_TVSHOWS_PATH,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_MODEL,
    DEFAULT_WORKERS,
)
from config.models import AppConfig


def load_config() -> AppConfig:

    load_dotenv()

    languages = os.getenv(
        "TARGET_LANGUAGES",
        ",".join(DEFAULT_TARGET_LANGUAGES),
    )

    return AppConfig(
        media={
            "movies_path": os.getenv(
                "MOVIES_PATH",
                DEFAULT_MOVIES_PATH,
            ),
            "tvshows_path": os.getenv(
                "TVSHOWS_PATH",
                DEFAULT_TVSHOWS_PATH,
            ),
        },
        whisper={
            "model": os.getenv(
                "WHISPER_MODEL",
                DEFAULT_WHISPER_MODEL,
            ),
            "device": os.getenv(
                "WHISPER_DEVICE",
                DEFAULT_WHISPER_DEVICE,
            ),
        },
        languages={
            "targets": [lang.strip() for lang in languages.split(",")],
        },
        workers={
            "count": int(
                os.getenv(
                    "WORKERS",
                    DEFAULT_WORKERS,
                )
            ),
        },
        database={
            "path": os.getenv(
                "DATABASE_PATH",
                DEFAULT_DATABASE_PATH,
            ),
        },
        output={
            "subtitle_format": os.getenv(
                "SUBTITLE_FORMAT",
                DEFAULT_SUBTITLE_FORMAT,
            ),
            "subtitle_suffix": os.getenv(
                "SUBTITLE_SUFFIX",
                DEFAULT_SUBTITLE_SUFFIX,
            ),
        },
    )
