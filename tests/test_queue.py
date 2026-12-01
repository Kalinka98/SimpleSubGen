from datetime import datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import inspect

from config.loader import load_config
from core.languages import get_language
from database.connection import create_database
from database.constants import COMPLETED, MAX_ATTEMPTS, PROCESSING, SKIPPED
from database.models import SubtitleJob
from scanner.scanner import MediaScanner


def scanner(queue):
    return MediaScanner(queue, [get_language("en"), get_language("bg")], "ai")


def test_partial_multilingual_failure_is_retried(queue, tmp_path):
    video = tmp_path / "movie.mkv"
    video.touch()
    queue.add_file(str(video))
    job = queue.get_next_job()
    video.with_suffix(".ai.en.srt").write_text("finished English")
    queue.fail(job.id, "Bulgarian translation failed")
    assert scanner(queue).scan_folder(str(tmp_path)) == (1, 1, 0)
    retry = queue.get_next_job()
    assert retry.id == job.id
    assert retry.attempts == 2
    assert retry.error is None


def test_complete_file_never_becomes_pending(queue, tmp_path):
    video = tmp_path / "movie.mkv"
    video.touch()
    for language in ("en", "bg"):
        video.with_suffix(f".ai.{language}.srt").write_text("finished")
    assert scanner(queue).scan_folder(str(tmp_path)) == (1, 0, 1)
    assert queue.get_next_job() is None
    assert queue.add_file(str(video), needs_subtitles=False).status == SKIPPED


@pytest.mark.parametrize("status", [COMPLETED, SKIPPED])
def test_missing_outputs_requeue_finished_jobs(queue, sessions, tmp_path, status):
    video = tmp_path / "movie.mkv"
    video.touch()
    with sessions() as session:
        job = SubtitleJob(
            filepath=str(video),
            status=status,
            attempts=MAX_ATTEMPTS,
            completed_at=datetime.fromisoformat("2020-01-01"),
            skip_reason="old reason",
        )
        session.add(job)
        session.commit()
        job_id = job.id
    assert scanner(queue).scan_folder(str(tmp_path)) == (1, 1, 0)
    job = queue.get_next_job()
    assert job.id == job_id
    assert job.attempts == 1
    assert job.completed_at is None
    assert job.skip_reason is None


def test_retry_limit_is_respected_and_not_counted_as_queued(queue, tmp_path):
    video = tmp_path / "movie.mkv"
    video.touch()
    for attempt in range(MAX_ATTEMPTS):
        queue.add_file(str(video))
        job = queue.get_next_job()
        assert job.attempts == attempt + 1
        queue.fail(job.id, "permanent failure")
    assert scanner(queue).scan_folder(str(tmp_path)) == (1, 0, 1)
    assert queue.get_next_job() is None


@pytest.mark.parametrize("needs_subtitles", [False, True])
def test_rescan_does_not_change_processing_job(queue, needs_subtitles):
    queue.add_file("active.mkv")
    job = queue.get_next_job()
    result = queue.add_file("active.mkv", needs_subtitles=needs_subtitles)
    assert result.status == PROCESSING
    assert result.attempts == job.attempts
    assert result.started_at == job.started_at
    assert queue.get_next_job() is None


def test_restart_recovers_claimed_job(queue):
    original = queue.add_file("interrupted.mkv")
    queue.get_next_job()
    queue.recover_stale_jobs()
    recovered = queue.get_next_job()
    assert recovered.id == original.id
    assert recovered.attempts == 2


def test_timestamp_defaults_and_updates_use_current_local_time(monkeypatch, queue, sessions):
    clock = [datetime.fromisoformat("2020-01-01T10:00:00")]
    monkeypatch.setattr("database.models.datetime", SimpleNamespace(now=lambda: clock[0]))
    first = queue.add_file("first.mkv")
    assert first.created_at == clock[0]
    assert first.updated_at == clock[0]
    clock[0] = datetime.fromisoformat("2020-01-01T10:01:00")
    second = queue.add_file("second.mkv")
    assert second.created_at == clock[0]
    assert second.created_at != first.created_at
    claimed = queue.get_next_job()
    assert claimed.started_at == clock[0]
    clock[0] = datetime.fromisoformat("2020-01-01T10:02:00")
    queue.complete(claimed.id)
    with sessions() as session:
        stored = session.get(SubtitleJob, claimed.id)
        assert stored.completed_at == clock[0]
        assert stored.updated_at == clock[0]
        assert stored.updated_at.tzinfo is None
        assert stored.created_at == first.created_at


def test_existing_database_gets_indexes_without_changing_jobs(sessions):
    engine = sessions.kw["bind"]
    with sessions() as session:
        job = SubtitleJob(filepath="preserved.mkv", status=COMPLETED, attempts=2)
        session.add(job)
        session.commit()
        original = {
            column.name: getattr(job, column.name) for column in SubtitleJob.__table__.columns
        }
    for index in SubtitleJob.__table__.indexes:
        index.drop(engine)
    assert inspect(engine).get_indexes("jobs") == []
    for _ in range(2):
        migrated = create_database(load_config())
        migrated.kw["bind"].dispose()
    indexed_columns = {
        tuple(index["column_names"]) for index in inspect(engine).get_indexes("jobs")
    }
    assert indexed_columns == {("filepath",), ("status",)}
    with sessions() as session:
        stored = session.get(SubtitleJob, original["id"])
        assert {
            column.name: getattr(stored, column.name) for column in SubtitleJob.__table__.columns
        } == original
