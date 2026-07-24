from core.logger import logger
from subtitles.writer import SubtitleWriter
from transcription.transcriber import Transcriber


class Worker:
    def __init__(
        self,
        queue,
        config,
    ):

        self.queue = queue
        self.config = config

        self.transcriber = Transcriber()

        self.writer = SubtitleWriter()

    def process_job(
        self,
        job,
    ):

        try:
            segments = self.transcriber.transcribe(
                job.filepath,
            )

            self.writer.write(
                job.filepath,
                self.config.languages.targets[0],
                segments,
                self.config.output.subtitle_suffix,
            )

            self.queue.complete(job.id)

        except Exception as e:
            logger.error(f"{job.filepath} failed due to error: {e}")
            self.queue.fail(
                job.id,
                str(e),
            )
