from __future__ import annotations

import re

from config.loader import load_config
from core.logger import logger
from media.models import AudioTrack


class AudioSelector:
    def __init__(self) -> None:

        self.config = load_config()

        self.COMMENTARY_WORDS = {
            "commentary",
            "director",
            "cast",
            "crew",
            "interview",
        }
        self.ORIGINAL_WORDS = {
            "original",
        }

        self.DESCRIPTION_WORDS = {
            "descriptive",
            "description",
            "audio description",
            "visually impaired",
            "vi",
        }

        self.HEARING_IMPAIRED_WORDS = {
            "sdh",
            "cc",
            "hearing impaired",
        }

        self.LOSSLESS_CODECS = {
            "truehd",
            "dts",
            "dts-hd",
            "flac",
        }

    def score_audio(self, track: AudioTrack) -> int:
        score = 0

        title = (track.title or "").lower()

        # Language preference
        if track.language in self.config.languages.preferred_audio_languages:
            score += 100

        elif track.language in self.config.languages.targets:
            score += 30

        # Default track
        if track.is_default:
            score += 10

        # Original audio
        for word in self.ORIGINAL_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", title):
                score += 20
                break

        # Channels
        if track.channels:
            if track.channels >= 6:
                score += 15
            elif track.channels >= 2:
                score += 5

        # Codec quality
        codec = (track.codec or "").lower()

        if codec in self.LOSSLESS_CODECS:
            score += 20

        # Negative signals
        for word in self.COMMENTARY_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", title):
                score -= 200
                break

        for word in self.DESCRIPTION_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", title):
                score -= 200
                break

        for word in self.HEARING_IMPAIRED_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", title):
                score -= 100
                break

        return score

    def select(
        self,
        tracks: list[AudioTrack],
    ) -> AudioTrack:

        if not tracks:
            raise ValueError("No audio tracks found")

        scored_tracks = [(track, self.score_audio(track)) for track in tracks]

        ranked = sorted(
            scored_tracks,
            key=lambda x: x[1],
            reverse=True,
        )
        logger.media("Available tracks:")
        for rank, (track, score) in enumerate(ranked, start=1):
            logger.media(
                f"Rank:#{rank} | "
                f"Language: {track.language.english_name if track.language else 'Unknown'} | "
                f"Title: {track.title if track.title else 'Unknown'} | "
                f"Score: {score}"
            )
        logger.media("Selected highest scoring")

        return ranked[0][0]
