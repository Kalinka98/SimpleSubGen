import gc
import time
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
        start = time.perf_counter()
        audio = None
        sample = None

        try:
            # Inspect media

            tracks = self.inspector.inspect(job.filepath)
            selected = self.selector.select(tracks)

            # Extract audio

            audio = self.extractor.extract(
                job.filepath,
                selected,
            )

            language = selected.language

            if language is None:
                # Detect language & transcribe
                sample = self.extractor.extract_language_sample(audio)

                with WhisperTranscriber() as transcriber:
                    language = transcriber.detect_language(sample)

                    transcription = transcriber.transcribe(
                        audio,
                        language=language,
                    )
            else:
                with WhisperTranscriber() as transcriber:
                    transcription = transcriber.transcribe(
                        audio,
                        language=language,
                    )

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

            self.queue.complete(job.id)
            elapsed = time.perf_counter() - start
            logger.success(f"Completed {job.filepath}, time elapsed: {elapsed:.1f}s")

        except Exception as exc:
            logger.error(f"{job.filepath} failed: {exc}")

            self.queue.fail(
                job.id,
                str(exc),
            )

        finally:
            gc.collect()

            if sample is not None:
                self.extractor.cleanup(sample.parent)

            if audio is not None:
                self.extractor.cleanup(audio)
