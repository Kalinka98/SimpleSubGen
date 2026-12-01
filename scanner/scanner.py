from pathlib import Path

from core.languages import Language
from core.logger import logger
from database.constants import PENDING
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
    ) -> tuple[int, int, int]:

        path = Path(folder)
        discovered = 0
        queued = 0
        skipped = 0

        if not path.exists():
            logger.error(f"{path} does not exist")
            return discovered, queued, skipped

        for file in path.rglob("*"):
            if not file.is_file():
                continue

            if not is_video_file(file):
                continue

            discovered += 1
            needs_subtitles = not all(
                has_ai_subtitle(file, language, self.suffix) for language in self.languages
            )
            job = self.queue.add_file(str(file), needs_subtitles=needs_subtitles)
            if job.status == PENDING:
                queued += 1
            else:
                skipped += 1
        return discovered, queued, skipped
