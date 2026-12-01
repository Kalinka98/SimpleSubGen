import pytest
from pydantic import ValidationError

from config.loader import load_config


def test_missing_optional_environment_uses_valid_defaults(monkeypatch):
    for name in (
        "MEDIA_PATHS",
        "TARGET_LANGUAGES",
        "PREFERRED_AUDIO_LANGUAGE",
        "TRANSLATION_BATCH_SIZE",
    ):
        monkeypatch.delenv(name)
    config = load_config()
    assert config.media.media_folders == ["/movies", "/tvshows"]
    assert [language.iso639_1 for language in config.languages.targets] == ["en"]
    assert [language.iso639_1 for language in config.languages.preferred_audio_languages] == ["en"]
    assert config.nllb.batch_size == 8


def test_empty_path_entries_do_not_scan_current_directory(monkeypatch):
    monkeypatch.setenv("MEDIA_PATHS", " /movies, ,/tvshows, ")
    assert load_config().media.media_folders == ["/movies", "/tvshows"]


@pytest.mark.parametrize(
    "name,value",
    [
        ("MEDIA_PATHS", " , "),
        ("SCANNER_INTERVAL", "0"),
        ("TRANSLATION_BATCH_SIZE", "0"),
        ("TRANSLATION_BATCH_SIZE", "-1"),
    ],
)
def test_invalid_settings_fail_before_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        load_config()
