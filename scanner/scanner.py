from pathlib import Path

from core.languages import Language
from core.logger import logger
from job_queue.manager import QueueManager
from scanner.media import (
    has_ai_subtitle,
    is_video_file,
)


class MediaScanner:
    def __init__(self, queue, languages, suffix):
        self.queue: QueueManager = queue
        self.languages: list[Language] = languages
        self.suffix = suffix

    def scan_folder(
        self,
        folder: str,
    ):

        path = Path(folder)

        if not path.exists():
            logger.error(f"{path} does not exist")
            return

        discovered = 0
        queued = 0
        skipped = 0

        for file in path.rglob("*"):
            if not file.is_file():
                continue

            if not is_video_file(file):
                continue

            discovered += 1
            existing = False

            for language in self.languages:
                if has_ai_subtitle(file, language, self.suffix):
                    existing = True
                    break

            if existing:
                job = self.queue.add_file(str(file))
                skipped += 1
                self.queue.skip(
                    job.id,
                    "AI subtitle already exists",
                )
            else:
                queued += 1
                self.queue.add_file(str(file))

        logger.scan(
            f"Scan for '{path}' complete: {discovered} files found | {queued} queued | {skipped} skipped"
        )
