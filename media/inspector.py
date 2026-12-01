from __future__ import annotations

import json
import subprocess
from pathlib import Path

from core.languages import get_language
from core.logger import logger

from .models import AudioTrack


class MediaInspector:
    def inspect(self, filepath: str | Path) -> list[AudioTrack]:

        filepath = Path(filepath)

        logger.media(f"Inspecting {filepath.name}")

        command = [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            str(filepath),
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        )

        data = json.loads(result.stdout)

        tracks = []

        for stream in data["streams"]:
            if stream["codec_type"] != "audio":
                continue

            tags = stream.get(
                "tags",
                {},
            )

            raw_language = tags.get("language")

            language = None
            if raw_language:
                try:
                    language = get_language(raw_language)
                except ValueError:
                    logger.media(f"Unknown audio language tag: {raw_language}")

            tracks.append(
                AudioTrack(
                    index=stream["index"],
                    language=language,
                    title=tags.get("title"),
                    codec=stream.get("codec_name"),
                    channels=stream.get("channels"),
                    is_default=bool(stream.get("disposition", {}).get("default")),
                )
            )

        return tracks
