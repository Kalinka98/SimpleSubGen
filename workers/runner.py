import time

from job_queue.manager import QueueManager
from workers.worker import Worker


class Runner:
    def __init__(
        self,
        queue: QueueManager,
    ):

        self.queue = queue

        self.worker = Worker(
            queue,
        )

    def start(self):

        try:
            while True:
                job = self.queue.get_next_job()
                if job is None:
                    self.worker.unload_models()
                    time.sleep(5)
                    continue
                self.worker.process_job(job)
        finally:
            self.worker.unload_models()
