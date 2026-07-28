from __future__ import annotations

from pathlib import Path

from config.loader import load_config
from core.logger import logger
from core.models import SubtitleDocument


class SubtitleWriter:
    def __init__(self) -> None:
        self.config = load_config()

    def write(
        self,
        document: SubtitleDocument,
        video_path: str | Path,
    ) -> Path:

        video_path = Path(video_path)

        subtitle_path = video_path.with_suffix(
            f".{self.config.output.subtitle_suffix}.{document.language.iso639_1}.srt"
        )

        logger.subtitle(f"Writing {subtitle_path.name}")

        with subtitle_path.open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as f:
            for index, segment in enumerate(
                document.segments,
                start=1,
            ):
                f.write(f"{index}\n")

                f.write(
                    f"{self._format_time(segment.start)} --> {self._format_time(segment.end)}\n"
                )

                f.write(segment.text.strip())

                f.write("\n\n")

        return subtitle_path

    @staticmethod
    def _format_time(seconds: float) -> str:

        milliseconds = int(round(seconds * 1000))

        hours = milliseconds // 3_600_000
        milliseconds %= 3_600_000

        minutes = milliseconds // 60_000
        milliseconds %= 60_000

        seconds = milliseconds // 1000
        milliseconds %= 1000

        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
