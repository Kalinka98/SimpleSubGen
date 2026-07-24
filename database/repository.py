from database.models import SubtitleJob


def add_job(session, filepath):

    job = SubtitleJob(filepath=filepath)

    session.add(job)
    session.commit()

    return job


def get_pending_job(session):

    return session.query(SubtitleJob).filter(SubtitleJob.status == "pending").first()


def complete_job(session, job):

    job.status = "completed"

    session.commit()


def fail_job(session, job, error):

    job.status = "failed"
    job.error = error

    session.commit()
