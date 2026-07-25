from contextlib import ExitStack

from core.logger import logger
from core.models import SubtitleDocument
from subtitles.writer import SubtitleWriter
from transcription.transcriber import WhisperTranscriber
from translation.translator import NLLBTranslator


class Worker:
    def __init__(
        self,
        queue,
        config,
    ):

        self.queue = queue
        self.config = config

    def process_job(self, job):
        logger.worker(f"Processing {job.filepath}")

        try:
            writer = SubtitleWriter()

            # 1. Whisper
            with WhisperTranscriber() as transcriber:
                transcription = transcriber.transcribe(job.filepath)

            logger.success(f"Detected language: {transcription.source_language}")

            # 2. Prepare translator only if needed

            with ExitStack() as stack:
                translator = None

                for target in self.config.target_languages:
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
