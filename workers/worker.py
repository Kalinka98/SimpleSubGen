import gc
from contextlib import ExitStack

from config.loader import load_config
from core.logger import logger
from core.models import SubtitleDocument
from database.models import SubtitleJob
from job_queue.manager import QueueManager
from media.extractor import AudioExtractor
from media.inspector import MediaInspector
from media.selector import AudioSelector
from subtitles.writer import SubtitleWriter
from transcription.transcriber import WhisperTranscriber
from translation.translator import NLLBTranslator


class Worker:
    def __init__(
        self,
        queue: QueueManager,
    ):
        self.queue = queue
        self.config = load_config()

        self.inspector = MediaInspector()
        self.selector = AudioSelector()
        self.extractor = AudioExtractor()
        self.writer = SubtitleWriter()

    def process_job(
        self,
        job: SubtitleJob,
    ) -> None:

        logger.worker(f"Processing {job.filepath}")

        audio = None

        try:
            # Inspect media

            tracks = self.inspector.inspect(job.filepath)

            selected = self.selector.select(tracks)

            logger.media(
                f"Selected audio track "
                f"{selected.index}: "
                f"name: {selected.title if selected.title else 'Unknown'}"
                f"{selected.language.english_name if selected.language else 'Unknown'} "
            )

            # Extract audio

            audio = self.extractor.extract(
                job.filepath,
                selected,
            )

            # Transcribe

            with WhisperTranscriber() as transcriber:
                transcription = transcriber.transcribe(audio)
            del transcriber

            # Translate & write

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

                    self.writer.write(
                        document,
                        job.filepath,
                    )

            # Success

            self.queue.complete(job.id)

            logger.success(f"Completed {job.filepath}")

        except Exception as exc:
            logger.error(f"{job.filepath} failed: {exc}")

            self.queue.fail(
                job.id,
                str(exc),
            )

        finally:
            gc.collect()
            if audio is not None:
                self.extractor.cleanup(audio)
