from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

from config.loader import load_config
from core.logger import logger
from core.models import SubtitleDocument
from scanner.media import get_ai_subtitle_path


class SubtitleWriter:
    def __init__(self) -> None:
        self.config = load_config()

    def write(
        self,
        document: SubtitleDocument,
        video_path: str | Path,
    ) -> Path:

        video_path = Path(video_path)

        subtitle_path = get_ai_subtitle_path(
            video_path, document.language, self.config.output.subtitle_suffix
        )

        logger.subtitle(f"Writing {subtitle_path.name}")

        temporary_path = None
        candidate = subtitle_path.with_name(f".{subtitle_path.name}.{uuid4().hex}.tmp")
        try:
            # Exclusive creation preserves the normal output permissions/umask.
            with candidate.open("x", encoding="utf-8", newline="\n") as f:
                temporary_path = candidate
                for index, segment in enumerate(document.segments, start=1):
                    f.write(f"{index}\n")
                    f.write(
                        f"{self._format_time(segment.start)} --> {self._format_time(segment.end)}\n"
                    )
                    f.write(segment.text.strip())
                    f.write("\n\n")
                f.flush()
                os.fsync(f.fileno())
            if subtitle_path.exists():
                temporary_path.chmod(subtitle_path.stat().st_mode & 0o777)
            os.replace(temporary_path, subtitle_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        return subtitle_path

    @staticmethod
    def _format_time(seconds: float) -> str:

        milliseconds = round(seconds * 1000)

        hours = milliseconds // 3_600_000
        milliseconds %= 3_600_000

        minutes = milliseconds // 60_000
        milliseconds %= 60_000

        seconds = milliseconds // 1000
        milliseconds %= 1000

        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
