from pathlib import Path


class SubtitleWriter:
    def write(
        self,
        video_path,
        language,
        segments,
        suffix,
    ):

        output = Path(video_path).parent / f"{Path(video_path).stem}.{suffix}.{language}.srt"

        with open(
            output,
            "w",
            encoding="utf-8",
        ) as f:
            f.write("1\n")

            f.write("00:00:00,000 --> 00:00:02,000\n")

            f.write("SimpleSubGen placeholder\n")

        return output
