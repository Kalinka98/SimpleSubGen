from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Language:
    iso639_1: str
    iso639_2t: str
    iso639_2b: str
    nllb: str | None
    english_name: str
    native_name: str


# Canonical language definitions

LANGUAGES: dict[str, Language] = {
    "af": Language(
        "af",
        "afr",
        "afr",
        "afr_Latn",
        "Afrikaans",
        "Afrikaans",
    ),
    "ar": Language(
        "ar",
        "ara",
        "ara",
        "arb_Arab",
        "Arabic",
        "العربية",
    ),
    "bg": Language(
        "bg",
        "bul",
        "bul",
        "bul_Cyrl",
        "Bulgarian",
        "Български",
    ),
    "ca": Language(
        "ca",
        "cat",
        "cat",
        "cat_Latn",
        "Catalan",
        "Català",
    ),
    "cs": Language(
        "cs",
        "ces",
        "cze",
        "ces_Latn",
        "Czech",
        "Čeština",
    ),
    "da": Language(
        "da",
        "dan",
        "dan",
        "dan_Latn",
        "Danish",
        "Dansk",
    ),
    "de": Language(
        "de",
        "deu",
        "ger",
        "deu_Latn",
        "German",
        "Deutsch",
    ),
    "el": Language(
        "el",
        "ell",
        "gre",
        "ell_Grek",
        "Greek",
        "Ελληνικά",
    ),
    "en": Language(
        "en",
        "eng",
        "eng",
        "eng_Latn",
        "English",
        "English",
    ),
    "es": Language(
        "es",
        "spa",
        "spa",
        "spa_Latn",
        "Spanish",
        "Español",
    ),
    "et": Language(
        "et",
        "est",
        "est",
        "est_Latn",
        "Estonian",
        "Eesti",
    ),
    "fi": Language(
        "fi",
        "fin",
        "fin",
        "fin_Latn",
        "Finnish",
        "Suomi",
    ),
    "fr": Language(
        "fr",
        "fra",
        "fre",
        "fra_Latn",
        "French",
        "Français",
    ),
    "he": Language(
        "he",
        "heb",
        "heb",
        "heb_Hebr",
        "Hebrew",
        "עברית",
    ),
    "hi": Language(
        "hi",
        "hin",
        "hin",
        "hin_Deva",
        "Hindi",
        "हिन्दी",
    ),
    "hr": Language(
        "hr",
        "hrv",
        "hrv",
        "hrv_Latn",
        "Croatian",
        "Hrvatski",
    ),
    "hu": Language(
        "hu",
        "hun",
        "hun",
        "hun_Latn",
        "Hungarian",
        "Magyar",
    ),
    "it": Language(
        "it",
        "ita",
        "ita",
        "ita_Latn",
        "Italian",
        "Italiano",
    ),
    "ja": Language(
        "ja",
        "jpn",
        "jpn",
        "jpn_Jpan",
        "Japanese",
        "日本語",
    ),
    "ko": Language(
        "ko",
        "kor",
        "kor",
        "kor_Hang",
        "Korean",
        "한국어",
    ),
    "nl": Language(
        "nl",
        "nld",
        "dut",
        "nld_Latn",
        "Dutch",
        "Nederlands",
    ),
    "no": Language(
        "no",
        "nor",
        "nor",
        "nob_Latn",
        "Norwegian",
        "Norsk",
    ),
    "pl": Language(
        "pl",
        "pol",
        "pol",
        "pol_Latn",
        "Polish",
        "Polski",
    ),
    "pt": Language(
        "pt",
        "por",
        "por",
        "por_Latn",
        "Portuguese",
        "Português",
    ),
    "ro": Language(
        "ro",
        "ron",
        "rum",
        "ron_Latn",
        "Romanian",
        "Română",
    ),
    "ru": Language(
        "ru",
        "rus",
        "rus",
        "rus_Cyrl",
        "Russian",
        "Русский",
    ),
    "sk": Language(
        "sk",
        "slk",
        "slo",
        "slk_Latn",
        "Slovak",
        "Slovenčina",
    ),
    "sv": Language(
        "sv",
        "swe",
        "swe",
        "swe_Latn",
        "Swedish",
        "Svenska",
    ),
    "tr": Language(
        "tr",
        "tur",
        "tur",
        "tur_Latn",
        "Turkish",
        "Türkçe",
    ),
    "uk": Language(
        "uk",
        "ukr",
        "ukr",
        "ukr_Cyrl",
        "Ukrainian",
        "Українська",
    ),
    "vi": Language(
        "vi",
        "vie",
        "vie",
        "vie_Latn",
        "Vietnamese",
        "Tiếng Việt",
    ),
    "zh": Language(
        "zh",
        "zho",
        "chi",
        "zho_Hans",
        "Chinese",
        "中文",
    ),
}

# Lookup tables


_BY_ISO1 = {lang.iso639_1.lower(): lang for lang in LANGUAGES.values()}

_BY_ISO2T = {lang.iso639_2t.lower(): lang for lang in LANGUAGES.values()}

_BY_ISO2B = {lang.iso639_2b.lower(): lang for lang in LANGUAGES.values()}

_BY_NLLB = {lang.nllb.lower(): lang for lang in LANGUAGES.values() if lang.nllb is not None}

_BY_NAME = {lang.english_name.lower(): lang for lang in LANGUAGES.values()}


def get_language(code: str) -> Language:
    """
    Resolve any supported language identifier.
    """

    code = code.strip().lower()

    if code in _BY_ISO1:
        return _BY_ISO1[code]

    if code in _BY_ISO2T:
        return _BY_ISO2T[code]

    if code in _BY_ISO2B:
        return _BY_ISO2B[code]

    if code in _BY_NLLB:
        return _BY_NLLB[code]

    if code in _BY_NAME:
        return _BY_NAME[code]

    raise ValueError(f"Unsupported language: {code}")


def to_nllb(code: str) -> str:
    language = get_language(code)

    if language.nllb is None:
        raise ValueError(f"{code} is not supported by NLLB.")

    return language.nllb
