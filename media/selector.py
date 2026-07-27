from core.languages import get_language

from .models import AudioTrack


class AudioSelector:
    PREFERRED_LANGUAGES = (
        get_language("en"),
        get_language("ja"),
    )

    def select(
        self,
        tracks: list[AudioTrack],
    ) -> AudioTrack:

        if not tracks:
            raise RuntimeError("No audio tracks found.")

        #
        # Preferred language
        #

        for language in self.PREFERRED_LANGUAGES:
            for track in tracks:
                if track.language == language:
                    return track

        #
        # Default
        #

        for track in tracks:
            if track.default:
                return track

        #
        # First
        #

        return tracks[0]
