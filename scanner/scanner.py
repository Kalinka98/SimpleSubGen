from pathlib import Path

from scanner.media import (
    has_ai_subtitle,
    is_video_file,
)


class MediaScanner:
    def __init__(self, queue, languages, suffix):
        self.queue = queue
        self.languages = languages
        self.suffix = suffix

    def scan_folder(
        self,
        folder: str,
    ):

        path = Path(folder)

        if not path.exists():
            return

        for file in path.rglob("*"):
            if not file.is_file():
                continue

            if not is_video_file(file):
                continue

            existing = False

            for language in self.languages:
                if has_ai_subtitle(file, language, self.suffix):
                    existing = True
                    break

            if existing:
                job = self.queue.add_file(str(file))

                self.queue.skip(
                    job.id,
                    "AI subtitle already exists",
                )

            else:
                self.queue.add_file(str(file))
