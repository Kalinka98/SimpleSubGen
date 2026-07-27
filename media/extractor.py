from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from rich.console import Console

from core.logger import logger

from .models import AudioTrack


class AudioExtractor:
    console = Console()

    def extract(
        self,
        filepath: str | Path,
        track: AudioTrack,
    ) -> Path:

        filepath = Path(filepath)

        fd, temp_path = tempfile.mkstemp(suffix=".wav")

        os.close(fd)

        output = Path(temp_path)

        logger.media(f"Extracting audio track {track.index} from {filepath.name}")

        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(filepath),
            "-map",
            f"0:{track.index}",
            "-vn",
            "-acodec",
            "pcm_s16le",
            str(output),
        ]

        with self.console.status(
            "[bold green]Extracting audio track...",
            spinner="dots",
        ):
            subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )

        return output

    def cleanup(
        self,
        filepath: Path,
    ) -> None:

        try:
            filepath.unlink(missing_ok=True)

        except PermissionError:
            logger.warning(f"Could not remove temporary file: {filepath}")
