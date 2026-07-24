import time

from workers.worker import Worker


class Runner:
    def __init__(
        self,
        queue,
        config,
    ):

        self.queue = queue

        self.worker = Worker(
            queue,
            config,
        )

    def start(self):

        while True:
            job = self.queue.get_next_job()

            if job is None:
                time.sleep(5)

                continue

            self.worker.process_job(job)
