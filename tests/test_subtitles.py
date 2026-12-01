import pytest

from core.languages import get_language
from core.models import Segment, SubtitleDocument
from subtitles.writer import SubtitleWriter


def document():
    return SubtitleDocument(get_language("bg"), [Segment(1.25, 2.5, " Здравей! ")])


def test_writes_complete_utf8_srt_and_no_temporary_files(tmp_path):
    output = SubtitleWriter().write(document(), tmp_path / "movie.mkv")
    assert output.name == "movie.ai.bg.srt"
    assert output.read_text() == "1\n00:00:01,250 --> 00:00:02,500\nЗдравей!\n\n"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("existing", [False, True])
def test_failed_write_does_not_publish_partial_subtitle(monkeypatch, tmp_path, existing):
    output = tmp_path / "movie.ai.bg.srt"
    if existing:
        output.write_text("previous complete subtitle")
    writer = SubtitleWriter()

    def fail(seconds):
        raise OSError("disk write failed")

    monkeypatch.setattr(writer, "_format_time", fail)
    with pytest.raises(OSError, match="disk write failed"):
        writer.write(document(), tmp_path / "movie.mkv")
    if existing:
        assert output.read_text() == "previous complete subtitle"
    else:
        assert not output.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_atomic_replace_preserves_previous_subtitle(monkeypatch, tmp_path):
    output = tmp_path / "movie.ai.bg.srt"
    output.write_text("previous complete subtitle")

    def fail(*args):
        raise PermissionError("replace failed")

    monkeypatch.setattr("subtitles.writer.os.replace", fail)
    with pytest.raises(PermissionError, match="replace failed"):
        SubtitleWriter().write(document(), tmp_path / "movie.mkv")
    assert output.read_text() == "previous complete subtitle"
    assert list(tmp_path.iterdir()) == [output]
