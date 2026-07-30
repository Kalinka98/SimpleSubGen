from core.languages import Language

VIDEO_EXTENSIONS = {
    ".mkv",
    ".mp4",
    ".avi",
    ".mov",
}


def is_video_file(path):

    return path.suffix.lower() in VIDEO_EXTENSIONS


def get_ai_subtitle_path(video_path, language: Language, suffix):

    return video_path.parent / f"{video_path.stem}.{suffix}.{language.iso639_1}.srt"


def has_ai_subtitle(video_path, language: Language, suffix):

    subtitle = get_ai_subtitle_path(video_path, language, suffix)

    return subtitle.exists()
