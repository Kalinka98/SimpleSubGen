import json
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.languages import get_language
from media.extractor import AudioExtractor
from media.inspector import MediaInspector
from media.models import AudioTrack
from media.selector import AudioSelector


@pytest.mark.parametrize("language", ["und", "unknown", "zxx", "xyz", ""])
def test_unknown_secondary_audio_does_not_abort_inspection(monkeypatch, language):
    payload = {
        "streams": [
            {"index": 0, "codec_type": "video"},
            {"index": 1, "codec_type": "audio", "tags": {"language": "eng"}},
            {"index": 2, "codec_type": "audio", "tags": {"language": language}},
        ]
    }
    monkeypatch.setattr(
        "media.inspector.subprocess.run",
        lambda *a, **k: SimpleNamespace(stdout=json.dumps(payload)),
    )
    tracks = MediaInspector().inspect("movie.mkv")
    assert tracks[0].language == get_language("en")
    assert tracks[1].language is None


@pytest.mark.parametrize("title", ["Movie English 5.1", "Civil War", "Acclaimed", "Forecast"])
def test_normal_audio_titles_are_not_penalized(title):
    track = AudioTrack(1, get_language("en"), title, "aac", 6, True)
    assert AudioSelector().score_audio(track) == 125


@pytest.mark.parametrize(
    "title,penalty",
    [
        ("English [VI]", 200),
        ("Audio Description", 200),
        ("English (CC)", 100),
        ("English SDH", 100),
        ("Director Commentary", 200),
    ],
)
def test_explicit_accessibility_and_commentary_markers_match(title, penalty):
    track = AudioTrack(1, get_language("en"), title, "aac", 6, True)
    assert AudioSelector().score_audio(track) == 125 - penalty


def test_extraction_failure_removes_partial_output(monkeypatch, tmp_path):
    import tempfile

    original_mkstemp = tempfile.mkstemp
    monkeypatch.setattr(
        "media.extractor.tempfile.mkstemp", lambda **kw: original_mkstemp(dir=tmp_path, **kw)
    )

    def fail(command, **kwargs):
        Path(command[-1]).write_bytes(b"partial WAV")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr("media.extractor.subprocess.run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        AudioExtractor().extract("movie.mkv", AudioTrack(1, None, None, None, None, False))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure_call", [1, 6])
def test_sampling_failure_removes_chunks_and_directory(monkeypatch, tmp_path, failure_call):
    import tempfile

    original_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr("media.extractor.tempfile.mkdtemp", lambda: original_mkdtemp(dir=tmp_path))
    monkeypatch.setattr(AudioExtractor, "_get_duration", lambda *a: 100)
    calls = 0

    def run(command, **kwargs):
        nonlocal calls
        calls += 1
        Path(command[-1]).write_bytes(b"partial WAV")
        if calls == failure_call:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr("media.extractor.subprocess.run", run)
    with pytest.raises(subprocess.CalledProcessError):
        AudioExtractor().extract_language_sample("audio.wav")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_extraction_normalizes_surround_audio_to_mono_16k(tmp_path):
    source = tmp_path / "surround.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(6)
        audio.setsampwidth(2)
        audio.setframerate(48000)
        audio.writeframes(b"\0" * 48000 * 6 * 2)
    extractor = AudioExtractor()
    output = extractor.extract(source, AudioTrack(0, None, None, "pcm_s16le", 6, False))
    try:
        with wave.open(str(output), "rb") as audio:
            assert audio.getnchannels() == 1
            assert audio.getframerate() == 16000
            assert audio.getsampwidth() == 2
            assert audio.getnframes() == 16000
    finally:
        extractor.cleanup(output)
