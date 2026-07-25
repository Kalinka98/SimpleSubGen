LANGUAGE_MAP = {
    "en": "eng_Latn",
    "bg": "bul_Cyrl",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "ru": "rus_Cyrl",
}


def to_nllb(code: str) -> str:
    try:
        return LANGUAGE_MAP[code]
    except KeyError:
        raise ValueError(f"Unsupported language: {code}")
