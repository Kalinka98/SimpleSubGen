from dataclasses import dataclass, field


@dataclass(slots=True)
class Segment:
    """A single subtitle segment."""

    start: float
    end: float
    text: str


@dataclass(slots=True)
class TranscriptionResult:
    """Output produced by Whisper."""

    source_language: str
    segments: list[Segment] = field(default_factory=list)


@dataclass(slots=True)
class SubtitleDocument:
    """Subtitle document in a single language."""

    language: str
    segments: list[Segment] = field(default_factory=list)
