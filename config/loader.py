import os

from dotenv import load_dotenv

from config.defaults import (
    DEFAULT_DATABASE_PATH,
    DEFAULT_MOVIES_PATH,
    DEFAULT_NLLB_MODEL,
    DEFAULT_PREFERRED_AUDIO_LANGUAGE,
    DEFAULT_SCANNER_INTERVAL,
    DEFAULT_SUBTITLE_FORMAT,
    DEFAULT_SUBTITLE_SUFFIX,
    DEFAULT_TARGET_LANGUAGES,
    DEFAULT_TVSHOWS_PATH,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_MODEL,
    DEFAULT_WORKERS,
)
from config.models import (
    AppConfig,
    DatabaseConfig,
    LanguageConfig,
    MediaConfig,
    NLLBConfig,
    OutputConfig,
    WhisperConfig,
    WorkerConfig,
)
from core.languages import get_language


def load_config() -> AppConfig:

    load_dotenv()

    target_languages = os.getenv(
        "TARGET_LANGUAGES",
        ",".join(DEFAULT_TARGET_LANGUAGES),
    )
    preferred_audio_languages = os.getenv(
        "PREFERRED_AUDIO_LANGUAGE", ",".join(DEFAULT_PREFERRED_AUDIO_LANGUAGE)
    )

    return AppConfig(
        media=MediaConfig(
            movies_path=os.getenv(
                "MOVIES_PATH",
                DEFAULT_MOVIES_PATH,
            ),
            tvshows_path=os.getenv(
                "TVSHOWS_PATH",
                DEFAULT_TVSHOWS_PATH,
            ),
            scanner_interval=int(os.getenv("SCANNER_INTERVAL", DEFAULT_SCANNER_INTERVAL)),
        ),
        whisper=WhisperConfig(
            model=os.getenv(
                "WHISPER_MODEL",
                DEFAULT_WHISPER_MODEL,
            ),
            device=os.getenv(
                "WHISPER_DEVICE",
                DEFAULT_WHISPER_DEVICE,
            ),
        ),
        nllb=NLLBConfig(model=os.getenv("NLLB_MODEL", DEFAULT_NLLB_MODEL)),
        languages=LanguageConfig(
            targets=[get_language(lang.strip()) for lang in target_languages.split(",")],
            preferred_audio_languages=[
                get_language(lang.strip()) for lang in preferred_audio_languages.split(",")
            ],
        ),
        workers=WorkerConfig(
            count=int(
                os.getenv(
                    "WORKERS",
                    DEFAULT_WORKERS,
                )
            ),
        ),
        database=DatabaseConfig(
            path=os.getenv(
                "DATABASE_PATH",
                DEFAULT_DATABASE_PATH,
            ),
        ),
        output=OutputConfig(
            subtitle_format=os.getenv(
                "SUBTITLE_FORMAT",
                DEFAULT_SUBTITLE_FORMAT,
            ),
            subtitle_suffix=os.getenv(
                "SUBTITLE_SUFFIX",
                DEFAULT_SUBTITLE_SUFFIX,
            ),
        ),
    )
