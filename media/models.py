from dataclasses import dataclass

from core.languages import Language


@dataclass(slots=True)
class AudioTrack:
    index: int
    language: Language | None
    title: str | None
    codec: str | None
    channels: int | None
    is_default: bool
