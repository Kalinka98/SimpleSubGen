from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from config.loader import load_config
from database.connection import create_database
from job_queue.manager import QueueManager


@pytest.fixture(autouse=True)
def local_config(monkeypatch, tmp_path):
    monkeypatch.setattr("config.loader.load_dotenv", lambda: None)
    for name, value in {
        "MEDIA_PATHS": str(tmp_path / "media"),
        "DATABASE_PATH": str(tmp_path / "state" / "jobs.db"),
        "TARGET_LANGUAGES": "en,bg",
        "PREFERRED_AUDIO_LANGUAGE": "en",
        "TRANSLATION_BATCH_SIZE": "2",
        "SCANNER_INTERVAL": "60",
        "WHISPER_DEVICE": "cuda",
        "SUBTITLE_SUFFIX": "ai",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def sessions():
    factory = create_database(load_config())
    yield factory
    factory.kw["bind"].dispose()


@pytest.fixture
def queue(sessions):
    return QueueManager(sessions)


@pytest.fixture
def model_runtime(monkeypatch):
    """Use the real wrappers with fake models, without CUDA or checkpoints."""
    import transcription.model as whisper_module
    import translation.model as nllb_module

    events, whisper_models, translation_models, tokenizers = [], [], [], []

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def __init__(self):
            self.src_lang = None
            self.calls = []

        def __call__(self, texts, **kwargs):
            self.calls.append((texts, kwargs, self.src_lang))
            return Inputs(input_ids=texts, attention_mask=[1] * len(texts))

        def convert_tokens_to_ids(self, language):
            return {"bul_Cyrl": 100, "fra_Latn": 101}[language]

        def batch_decode(self, output, **kwargs):
            return output

    def make_whisper(**kwargs):
        state = SimpleNamespace(parked=False)

        def park(**kwargs):
            assert kwargs == {"to_cpu": True}
            state.parked = True
            events.append("whisper.cpu")

        def activate():
            state.parked = False
            events.append("whisper.cuda")

        def transcribe(filepath, **kwargs):
            assert not state.parked
            events.append("whisper.transcribe")
            return SimpleNamespace(
                language="en",
                segments=[SimpleNamespace(start=0.0, end=1.0, text=" Hello! ")],
            )

        native = SimpleNamespace(
            unload_model=Mock(side_effect=park), load_model=Mock(side_effect=activate)
        )
        model = SimpleNamespace(model=native, transcribe=Mock(side_effect=transcribe))
        whisper_models.append(model)
        events.append("whisper.disk")
        return model

    def make_tokenizer(*args, **kwargs):
        tokenizer = Tokenizer()
        tokenizers.append(tokenizer)
        return tokenizer

    def make_translation(*args, **kwargs):
        model = SimpleNamespace(device="cpu")

        def move(device):
            model.device = device
            events.append(f"nllb.{device}")
            return model

        def generate(**kwargs):
            assert model.device == "cuda"
            events.append("nllb.translate")
            return [text + " translated" for text in kwargs["input_ids"]]

        model.to = Mock(side_effect=move)
        model.generate = Mock(side_effect=generate)
        translation_models.append(model)
        events.append("nllb.disk")
        return model

    whisper_factory = Mock(side_effect=make_whisper)
    translation_factory = Mock(side_effect=make_translation)
    tokenizer_factory = Mock(side_effect=make_tokenizer)
    monkeypatch.setattr(whisper_module, "load_faster_whisper", whisper_factory)
    monkeypatch.setattr(nllb_module.AutoTokenizer, "from_pretrained", tokenizer_factory)
    monkeypatch.setattr(nllb_module.AutoModelForSeq2SeqLM, "from_pretrained", translation_factory)
    monkeypatch.setattr(nllb_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(nllb_module.torch.cuda, "empty_cache", Mock())
    return SimpleNamespace(
        events=events,
        whisper_factory=whisper_factory,
        translation_factory=translation_factory,
        tokenizer_factory=tokenizer_factory,
        whisper_models=whisper_models,
        translation_models=translation_models,
        tokenizers=tokenizers,
    )
