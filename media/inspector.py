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

            disposition = stream.get(
                "disposition",
                {},
            )

            tags = stream.get(
                "tags",
                {},
            )

            raw_language = tags.get("language")

            language = get_language(raw_language) if raw_language else None

            tracks.append(
                AudioTrack(
                    index=stream["index"],
                    codec=stream.get(
                        "codec_name",
                        "",
                    ),
                    language=language,
                    title=tags.get("title"),
                    channels=stream.get(
                        "channels",
                        2,
                    ),
                    default=bool(
                        disposition.get(
                            "default",
                            0,
                        )
                    ),
                    forced=bool(
                        disposition.get(
                            "forced",
                            0,
                        )
                    ),
                )
            )

        return tracks
