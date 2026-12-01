from pathlib import Path
from unittest.mock import Mock

import pytest

from core.languages import get_language
from database.constants import COMPLETED, FAILED
from database.models import SubtitleJob
from media.models import AudioTrack
from scanner.scanner import MediaScanner
from workers.runner import Runner
from workers.worker import Worker


@pytest.fixture
def worker(queue, model_runtime, monkeypatch, tmp_path):
    worker = Worker(queue)
    track = AudioTrack(1, get_language("en"), None, "aac", 2, True)
    monkeypatch.setattr(worker.inspector, "inspect", Mock(return_value=[track]))

    def extract(filepath, track):
        output = tmp_path / (Path(filepath).stem + ".wav")
        output.write_bytes(b"mock audio")
        return output

    monkeypatch.setattr(worker.extractor, "extract", extract)
    monkeypatch.setattr("workers.runner.Worker", lambda queue: worker)
    yield worker
    worker.unload_models()


def enqueue(queue, tmp_path, name):
    video = tmp_path / f"{name}.mkv"
    video.touch()
    queue.add_file(str(video))
    return video


def test_models_load_once_per_queue_burst_and_release_when_idle(
    worker, queue, model_runtime, monkeypatch, tmp_path, sessions
):
    class StopPolling(Exception):
        pass

    def idle(seconds):
        assert not worker.transcriber._model.loaded
        assert not worker.translator._model.loaded
        raise StopPolling

    monkeypatch.setattr("workers.runner.time.sleep", idle)
    first = enqueue(queue, tmp_path, "first")
    second = enqueue(queue, tmp_path, "second")
    runner = Runner(queue)
    with pytest.raises(StopPolling):
        runner.start()
    assert model_runtime.whisper_factory.call_count == 1
    assert model_runtime.translation_factory.call_count == 1
    assert model_runtime.events == [
        "whisper.disk",
        "whisper.transcribe",
        "whisper.cpu",
        "nllb.disk",
        "nllb.cuda",
        "nllb.translate",
        "nllb.cpu",
        "whisper.cuda",
        "whisper.transcribe",
        "whisper.cpu",
        "nllb.cuda",
        "nllb.translate",
    ]
    for video in (first, second):
        assert video.with_suffix(".ai.en.srt").exists()
        assert video.with_suffix(".ai.bg.srt").exists()
        assert not video.with_suffix(".wav").exists()
    with sessions() as session:
        assert {job.status for job in session.query(SubtitleJob)} == {COMPLETED}
    enqueue(queue, tmp_path, "next-burst")
    with pytest.raises(StopPolling):
        runner.start()
    assert model_runtime.whisper_factory.call_count == 2
    assert model_runtime.translation_factory.call_count == 2


def test_transcription_only_jobs_never_load_translation_model(
    worker, queue, model_runtime, tmp_path
):
    worker.config.languages.targets = [get_language("en")]
    for name in ("first", "second"):
        enqueue(queue, tmp_path, name)
        worker.process_job(queue.get_next_job())
    assert model_runtime.whisper_factory.call_count == 1
    model_runtime.translation_factory.assert_not_called()
    assert "whisper.cpu" not in model_runtime.events


def test_partial_failure_retry_keeps_models_and_existing_output(
    worker, queue, model_runtime, monkeypatch, tmp_path, sessions
):
    video = enqueue(queue, tmp_path, "retry")
    original = worker.translator.translate
    calls = 0

    def translate(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary translation failure")
        return original(*args)

    monkeypatch.setattr(worker.translator, "translate", translate)
    job = queue.get_next_job()
    worker.process_job(job)
    english = video.with_suffix(".ai.en.srt")
    english.write_text("keep this completed subtitle")
    with sessions() as session:
        assert session.get(SubtitleJob, job.id).status == FAILED
    scanner = MediaScanner(queue, worker.config.languages.targets, "ai")
    assert scanner.scan_folder(str(tmp_path)) == (1, 1, 0)
    worker.process_job(queue.get_next_job())
    assert english.read_text() == "keep this completed subtitle"
    assert video.with_suffix(".ai.bg.srt").exists()
    assert model_runtime.whisper_factory.call_count == 1
    assert model_runtime.translation_factory.call_count == 1
    with sessions() as session:
        assert session.get(SubtitleJob, job.id).status == COMPLETED


def test_completed_outputs_bypass_models_entirely(worker, queue, model_runtime, tmp_path):
    video = enqueue(queue, tmp_path, "complete")
    for language in ("en", "bg"):
        video.with_suffix(f".ai.{language}.srt").write_text("already complete")
    worker.process_job(queue.get_next_job())
    model_runtime.whisper_factory.assert_not_called()
    model_runtime.translation_factory.assert_not_called()
    worker.inspector.inspect.assert_not_called()


def test_unknown_language_reuses_transcriber_and_cleans_sample(
    worker, queue, model_runtime, monkeypatch, tmp_path
):
    video = enqueue(queue, tmp_path, "unknown-language")
    worker.inspector.inspect.return_value[0].language = None
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    sample = sample_dir / "language_sample.wav"
    sample.write_bytes(b"mock sample")
    monkeypatch.setattr(worker.extractor, "extract_language_sample", lambda audio: sample)
    worker.process_job(queue.get_next_job())
    assert model_runtime.whisper_factory.call_count == 1
    assert model_runtime.whisper_models[0].transcribe.call_count == 2
    assert video.with_suffix(".ai.en.srt").exists()
    assert video.with_suffix(".ai.bg.srt").exists()
    assert not sample_dir.exists()
    assert not video.with_suffix(".wav").exists()


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_shutdown_releases_both_models_and_temporary_audio(
    worker, queue, model_runtime, monkeypatch, tmp_path, interruption
):
    first = enqueue(queue, tmp_path, "first")
    worker.process_job(queue.get_next_job())
    assert worker.translator._model.loaded
    enqueue(queue, tmp_path, "interrupted")
    monkeypatch.setattr(worker.transcriber, "transcribe", Mock(side_effect=interruption))
    with pytest.raises(interruption):
        Runner(queue).start()
    assert not worker.transcriber._model.loaded
    assert not worker.translator._model.loaded
    assert not list(tmp_path.glob("*.wav"))
    assert first.with_suffix(".ai.bg.srt").exists()


def test_unloading_one_model_still_releases_the_other(worker, monkeypatch):
    with monkeypatch.context() as scoped:
        scoped.setattr(worker.transcriber, "unload", Mock(side_effect=RuntimeError("cleanup")))
        release = Mock()
        scoped.setattr(worker.translator, "unload", release)
        with pytest.raises(RuntimeError, match="cleanup"):
            worker.unload_models()
        release.assert_called_once_with()


def test_failed_file_does_not_stop_remaining_jobs(
    worker, queue, model_runtime, monkeypatch, tmp_path, sessions
):
    first = enqueue(queue, tmp_path, "fails")
    second = enqueue(queue, tmp_path, "succeeds")
    original = worker.transcriber.transcribe

    def transcribe(audio, **kwargs):
        if Path(audio).stem == "fails":
            raise RuntimeError("decoder failed")
        return original(audio, **kwargs)

    monkeypatch.setattr(worker.transcriber, "transcribe", transcribe)
    for _ in range(2):
        worker.process_job(queue.get_next_job())
    assert model_runtime.whisper_factory.call_count == 1
    assert not first.with_suffix(".wav").exists()
    assert second.with_suffix(".ai.bg.srt").exists()
    with sessions() as session:
        statuses = {job.filepath: job.status for job in session.query(SubtitleJob)}
        assert statuses == {str(first): FAILED, str(second): COMPLETED}
