from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from rich.console import Console

from core.logger import logger

from .models import AudioTrack


class AudioExtractor:
    console = Console()

    def _get_duration(
        self,
        filepath: str | Path,
    ) -> float:

        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(filepath),
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        return float(result.stdout.strip())

    def extract_language_sample(
        self,
        audio: str | Path,
    ) -> Path:

        audio = Path(audio)

        duration = self._get_duration(audio)

        sample_duration = 15
        positions = [
            0.1,
            0.3,
            0.5,
            0.7,
            0.9,
        ]

        temp_dir = Path(tempfile.mkdtemp())

        try:
            chunks = []

            for index, position in enumerate(positions):
                start = max(0, duration * position - sample_duration / 2)
                chunk = temp_dir / f"chunk_{index}.wav"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-ss",
                        str(start),
                        "-i",
                        str(audio),
                        "-t",
                        str(sample_duration),
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        str(chunk),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                chunks.append(chunk)

            output = temp_dir / "language_sample.wav"
            concat_file = temp_dir / "concat.txt"
            with concat_file.open("w", encoding="utf-8") as f:
                for chunk in chunks:
                    f.write(f"file '{chunk.name}'\n")
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_file),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(output),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            sample_duration = self._get_duration(output)
            logger.media(f"Extracted sample audio with duration: {sample_duration}")
            return output
        except BaseException:
            self.cleanup(temp_dir)
            raise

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
            "-nostdin",
            "-y",
            "-i",
            str(filepath),
            "-map",
            f"0:{track.index}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
            str(output),
        ]

        try:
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
        except BaseException:
            self.cleanup(output)
            raise
        logger.success("Audio Track successfully extracted")
        return output

    def cleanup(
        self,
        filepath: str | Path,
    ) -> None:
        path = Path(filepath)
        try:
            if path.exists():
                if path.is_file():
                    path.unlink()

                elif path.is_dir():
                    shutil.rmtree(path)

        except OSError:
            logger.warning(f"Could not remove temporary file: {filepath}")
