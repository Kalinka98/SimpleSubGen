from unittest.mock import Mock

import pytest

from core.models import Segment
from transcription.model import FasterWhisperModel
from translation.model import NLLBModel


def test_whisper_restores_cpu_weights_without_reading_checkpoint(model_runtime):
    model = FasterWhisperModel()
    model.load()
    original = model._model
    model.park()
    model.park()
    assert model.loaded
    model.load()
    model.load()
    assert model._model is original
    assert model_runtime.whisper_factory.call_count == 1
    original.model.unload_model.assert_called_once_with(to_cpu=True)
    original.model.load_model.assert_called_once_with()
    model.unload()
    model.unload()
    assert not model.loaded


def test_nllb_restores_cpu_weights_without_reading_checkpoint(model_runtime):
    model = NLLBModel()
    model.load()
    original = model._model
    tokenizer = model._tokenizer
    model.park()
    model.park()
    assert model.loaded
    model.load()
    model.load()
    assert model._model is original
    assert model._tokenizer is tokenizer
    assert model_runtime.translation_factory.call_count == 1
    assert [call.args[0] for call in original.to.call_args_list] == ["cuda", "cpu", "cuda"]
    model.unload()
    model.unload()
    assert not model.loaded
    assert model._tokenizer is None


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_batched_translation_preserves_order_timings_and_source_text(
    model_runtime, monkeypatch, batch_size
):
    monkeypatch.setenv("TRANSLATION_BATCH_SIZE", str(batch_size))
    model = NLLBModel()
    model.load()
    segments = [Segment(index * 2, index * 2 + 1, f"line {index}") for index in range(5)]
    output = model.translate(segments, "en", "bg")
    assert [(s.start, s.end, s.text) for s in output] == [
        (s.start, s.end, s.text + " translated") for s in segments
    ]
    assert [s.text for s in segments] == [f"line {index}" for index in range(5)]
    assert model._model.generate.call_count == (5 + batch_size - 1) // batch_size
    for call in model._model.generate.call_args_list:
        assert call.kwargs["forced_bos_token_id"] == 100
        assert "attention_mask" in call.kwargs
    assert all(call[1]["padding"] for call in model._tokenizer.calls)
    assert all(call[2] == "eng_Latn" for call in model._tokenizer.calls)
    model.unload()


def test_empty_transcript_does_not_run_translation(model_runtime):
    model = NLLBModel()
    model.load()
    assert model.translate([], "en", "bg") == []
    model._model.generate.assert_not_called()
    model.unload()


def test_partial_nllb_load_is_released_and_can_be_retried(model_runtime):
    model = NLLBModel()
    original_factory = model_runtime.translation_factory.side_effect
    broken = Mock()
    broken.to.side_effect = RuntimeError("device allocation failed")
    model_runtime.translation_factory.side_effect = lambda *a, **k: broken
    with pytest.raises(RuntimeError, match="device allocation failed"):
        model.load()
    assert not model.loaded
    assert model._tokenizer is None
    model_runtime.translation_factory.side_effect = original_factory
    model.load()
    assert model.loaded
    model.unload()


@pytest.mark.parametrize("kind", ["whisper", "nllb"])
@pytest.mark.parametrize("operation", ["park", "restore"])
def test_failed_device_transfer_invalidates_cached_model(model_runtime, kind, operation):
    model = FasterWhisperModel() if kind == "whisper" else NLLBModel()
    model.load()
    if operation == "restore":
        model.park()
    if kind == "whisper":
        method = (
            model._model.model.unload_model
            if operation == "park"
            else model._model.model.load_model
        )
    else:
        method = model._model.to
    method.side_effect = RuntimeError("transfer failed")
    with pytest.raises(RuntimeError, match="transfer failed"):
        model.park() if operation == "park" else model.load()
    assert not model.loaded
    model.load()
    assert model.loaded
    model.unload()
