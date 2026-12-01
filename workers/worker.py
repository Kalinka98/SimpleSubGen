import time
from pathlib import Path

from config.loader import load_config
from core.logger import logger
from core.models import SubtitleDocument
from database.models import SubtitleJob
from job_queue.manager import QueueManager
from media.extractor import AudioExtractor
from media.inspector import MediaInspector
from media.selector import AudioSelector
from scanner.media import has_ai_subtitle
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
        self.transcriber = WhisperTranscriber()
        self.translator = NLLBTranslator()

    def unload_models(self) -> None:
        try:
            self.transcriber.unload()
        finally:
            self.translator.unload()

    def process_job(
        self,
        job: SubtitleJob,
    ) -> None:

        logger.worker(f"Processing {job.filepath}")
        start = time.perf_counter()
        audio = None
        sample = None

        try:
            targets = [
                target
                for target in self.config.languages.targets
                if not has_ai_subtitle(
                    Path(job.filepath), target, self.config.output.subtitle_suffix
                )
            ]
            if not targets:
                self.queue.complete(job.id)
                return

            # Inspect media

            tracks = self.inspector.inspect(job.filepath)
            selected = self.selector.select(tracks)

            # Extract audio

            audio = self.extractor.extract(
                job.filepath,
                selected,
            )

            language = selected.language
            self.translator.park()
            self.transcriber.load()

            if language is None:
                sample = self.extractor.extract_language_sample(audio)
                language = self.transcriber.detect_language(sample)

            transcription = self.transcriber.transcribe(audio, language=language)

            # Translate & write

            for target in targets:
                if target == transcription.source_language:
                    document = SubtitleDocument(
                        language=target,
                        segments=transcription.segments,
                    )
                else:
                    self.transcriber.park()
                    self.translator.load()
                    document = self.translator.translate(transcription, target)

                self.writer.write(document, job.filepath)

            self.queue.complete(job.id)
            elapsed = time.perf_counter() - start
            logger.success(f"Completed {job.filepath}, time elapsed: {elapsed:.1f}s")

        except Exception as exc:  # noqa: BLE001 - Persist file failures and continue the queue.
            logger.error(f"{job.filepath} failed: {exc}")

            self.queue.fail(
                job.id,
                str(exc),
            )

        finally:
            if sample is not None:
                self.extractor.cleanup(sample.parent)

            if audio is not None:
                self.extractor.cleanup(audio)
