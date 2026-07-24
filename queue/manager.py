from datetime import datetime

from database.constants import (
    COMPLETED,
    FAILED,
    PENDING,
    PROCESSING,
    SKIPPED,
)
from database.models import SubtitleJob


class QueueManager:
    def __init__(self, session_factory):
        self.session_factory = session_factory

    def add_file(self, filepath: str):

        with self.session_factory() as session:
            existing = session.query(SubtitleJob).filter(SubtitleJob.filepath == filepath).first()

            if existing:
                return existing

            job = SubtitleJob(
                filepath=filepath,
                status=PENDING,
            )

            session.add(job)
            session.commit()

            return job

    def get_next_job(self):

        with self.session_factory() as session:
            job = session.query(SubtitleJob).filter(SubtitleJob.status == PENDING).first()

            if not job:
                return None

            job.status = PROCESSING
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

            if job:
                job.status = SKIPPED
                job.skip_reason = reason
                job.updated_at = datetime.now()

                session.commit()
