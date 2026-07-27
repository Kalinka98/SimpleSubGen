from dataclasses import dataclass

from core.languages import Language


@dataclass(slots=True)
class AudioTrack:
    index: int
    codec: str
    language: Language | None
    title: str | None
    channels: int
    default: bool
    forced: bool
