from datetime import datetime

from database.constants import (
    COMPLETED,
    FAILED,
    MAX_ATTEMPTS,
    PENDING,
    PROCESSING,
    SKIPPED,
)
from database.models import SubtitleJob


class QueueManager:
    def __init__(self, session_factory):
        self.session_factory = session_factory

    def add_file(
        self,
        filepath: str,
        *,
        needs_subtitles: bool = True,
    ):

        with self.session_factory() as session:
            existing = session.query(SubtitleJob).filter(SubtitleJob.filepath == filepath).first()

            if existing:
                if existing.status in (PENDING, PROCESSING):
                    return existing

                if not needs_subtitles:
                    if existing.status not in (COMPLETED, SKIPPED):
                        existing.status = SKIPPED
                        existing.error = None
                        existing.skip_reason = "All requested AI subtitles already exist"
                        session.commit()
                    return existing

                if existing.status in (COMPLETED, SKIPPED):
                    existing.attempts = 0
                elif existing.status != FAILED or existing.attempts >= MAX_ATTEMPTS:
                    return existing

                existing.status = PENDING
                existing.error = None
                existing.skip_reason = None
                existing.started_at = None
                existing.completed_at = None
                session.commit()
                return existing

            job = SubtitleJob(
                filepath=filepath,
                status=PENDING if needs_subtitles else SKIPPED,
                skip_reason=None if needs_subtitles else "All requested AI subtitles already exist",
            )

            session.add(job)
            session.commit()

            return job

    def recover_stale_jobs(self):

        with self.session_factory() as session:
            jobs = session.query(SubtitleJob).filter(SubtitleJob.status == PROCESSING).all()

            for job in jobs:
                job.status = PENDING
                job.error = "Recovered after restart"

            session.commit()

    def get_next_job(self):

        with self.session_factory() as session:
            job: SubtitleJob = (
                session.query(SubtitleJob).filter(SubtitleJob.status == PENDING).first()
            )

            if not job:
                return None

            job.status = PROCESSING
            job.started_at = datetime.now()
            job.updated_at = datetime.now()
            job.attempts += 1
            session.commit()

            return job

    def complete(self, job_id: int):

        with self.session_factory() as session:
            job = session.get(
                SubtitleJob,
                job_id,
            )

            if job:
                job.status = COMPLETED
                job.error = None
                job.skip_reason = None
                job.completed_at = datetime.now()
                job.updated_at = datetime.now()
                session.commit()

    def fail(
        self,
        job_id: int,
        error: str,
    ):

        with self.session_factory() as session:
            job = session.get(
                SubtitleJob,
                job_id,
            )

            if job:
                job.status = FAILED
                job.updated_at = datetime.now()
                job.error = error
                session.commit()

    def skip(
        self,
        job_id: int,
        reason: str,
    ):

        with self.session_factory() as session:
            job = session.get(
                SubtitleJob,
                job_id,
            )

            if not job:
                return

            if job.status in (COMPLETED, SKIPPED, PROCESSING, FAILED):
                return

            job.status = SKIPPED
            job.skip_reason = reason
            job.updated_at = datetime.now()

            session.commit()
