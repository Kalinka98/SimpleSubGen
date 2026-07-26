from contextlib import ExitStack

from config.loader import load_config
from core.logger import logger
from core.models import SubtitleDocument
from database.models import SubtitleJob
from job_queue.manager import QueueManager
from subtitles.writer import SubtitleWriter
from transcription.transcriber import WhisperTranscriber
from translation.translator import NLLBTranslator


class Worker:
    def __init__(
        self,
        queue,
    ):

        self.queue: QueueManager = queue
        self.config = load_config()

    def process_job(self, job: SubtitleJob):
        logger.worker(f"Processing {job.filepath}")

        try:
            writer = SubtitleWriter()

            # 1. Whisper
            with ExitStack() as stack:
                transcriber = stack.enter_context(WhisperTranscriber())
                transcription = transcriber.transcribe(job.filepath)

                logger.success(f"Detected language: {transcription.source_language}")

            # 2. Prepare translator only if needed

            with ExitStack() as stack:
                translator = None

                for target in self.config.languages.targets:
                    if target == transcription.source_language:
                        document = SubtitleDocument(
                            language=target,
                            segments=transcription.segments,
                        )

                    else:
                        if translator is None:
                            translator = stack.enter_context(NLLBTranslator())

                        document = translator.translate(
                            transcription,
                            target,
                        )

                    writer.write(
                        document,
                        job.filepath,
                    )

            self.queue.complete(job.id)
            logger.success(f"Completed {job.filepath}")

        except Exception as e:
            logger.error(f"{job.filepath} failed due to error: {e}")
            self.queue.fail(
                job.id,
                str(e),
            )
