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
                status="pending",
            )

            session.add(job)
            session.commit()

            return job

    def get_next_job(self):

        with self.session_factory() as session:
            job = session.query(SubtitleJob).filter(SubtitleJob.status == "pending").first()

            if not job:
                return None

            job.status = "processing"
            session.commit()

            return job

    def complete(self, job_id: int):

        with self.session_factory() as session:
            job = session.get(
                SubtitleJob,
                job_id,
            )

            if job:
                job.status = "completed"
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
                job.status = "failed"
                job.error = error
                session.commit()
