"""Small native-model observations without importing inference libraries."""

from __future__ import annotations

from collections import Counter


def _dtype(value) -> str | None:
    # Torch dtypes stringify as torch.bfloat16; missing/mocked attributes are not evidence.
    if value is None:
        return None
    text = str(value)
    if text.startswith("torch."):
        text = text.removeprefix("torch.")
    return (
        text
        if text
        in {
            "float16",
            "bfloat16",
            "float32",
            "float64",
            "uint8",
            "int8",
            "int16",
            "int32",
            "int64",
            "bool",
            "float8_e4m3fn",
            "float8_e5m2",
        }
        else None
    )


def observe_model(model) -> dict:
    """Observe loaded state; quantized storage dtype is not its arithmetic precision."""
    dtype = _dtype(getattr(model, "dtype", None))
    counts = Counter()
    parameter_error = None
    try:
        for parameter in model.parameters():
            parameter_dtype = _dtype(parameter.dtype)
            if parameter_dtype is not None:
                counts[parameter_dtype] += int(parameter.numel())
    except (AttributeError, TypeError, RuntimeError) as error:
        parameter_error = f"Parameter dtype inventory unavailable: {type(error).__name__}"
    config = getattr(getattr(model, "config", None), "quantization_config", None)
    if config is not None and not isinstance(config, dict):
        convert = getattr(config, "to_dict", None)
        config = convert() if callable(convert) else None
    quantization = None
    if isinstance(config, dict):
        quantization = {}
        for key in (
            "load_in_4bit",
            "load_in_8bit",
            "bnb_4bit_quant_type",
            "bnb_4bit_use_double_quant",
        ):
            value = config.get(key)
            if isinstance(value, (str, bool, int, float)):
                quantization[key] = value
        value = config.get("bnb_4bit_compute_dtype")
        quantization["bnb_4bit_compute_dtype"] = _dtype(value)
        if value is not None and quantization["bnb_4bit_compute_dtype"] is None:
            quantization["compute_dtype_unavailable_reason"] = "Unrecognized native dtype"
    return {
        "model_dtype": dtype,
        "model_dtype_unavailable_reason": None if dtype else "Model exposes no recognized dtype",
        "parameter_dtype_counts": dict(sorted(counts.items())) or None,
        "parameter_dtype_counts_unavailable_reason": parameter_error
        or ("No parameter dtypes exposed" if not counts else None),
        "parameter_dtype_inventory_complete": parameter_error is None and bool(counts),
        "quantization": quantization,
        "quantization_unavailable_reason": None
        if quantization is not None
        else "No native quantization configuration exposed",
        "precision_note": "Observed model/parameter dtypes; quantized storage and compute differ",
    }


def _eos_ids(value) -> list[int] | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if (
        isinstance(value, (tuple, list))
        and value
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        return list(value)
    return None


def generation_telemetry(
    model,
    tokenizer,
    tokens,
    *,
    output_tokens: int,
    output_sequence_tokens: int,
    max_new_tokens: int | None = None,
    sequence_limit: int | None = None,
    generation_options: dict | None = None,
) -> dict:
    """Report observable stopping evidence without inventing a native stop reason."""
    options = generation_options or {}
    eos = _eos_ids(options.get("eos_token_id"))
    source = "generation argument" if eos is not None else None
    if eos is None:
        eos = _eos_ids(getattr(getattr(model, "generation_config", None), "eos_token_id", None))
        source = "model.generation_config" if eos is not None else None
    if eos is None:
        eos = _eos_ids(getattr(getattr(model, "config", None), "eos_token_id", None))
        source = "model.config fallback" if eos is not None else None
    last_token = int(tokens[-1]) if len(tokens) else None
    ended = last_token in eos if eos is not None and last_token is not None else None
    output_limit = output_tokens >= max_new_tokens if max_new_tokens is not None else None
    sequence_hit = output_sequence_tokens >= sequence_limit if sequence_limit is not None else None
    evidence = []
    if ended:
        evidence.append("configured_eos_at_final_token")
    if output_limit or sequence_hit:
        evidence.append("configured_token_limit_reached")
    return {
        "configured_eos_token_ids": eos,
        "configured_eos_source": source,
        "configured_eos_unavailable_reason": None
        if eos is not None
        else "No applicable native generation/configuration EOS exposed",
        "tokenizer_eos_token_ids": _eos_ids(getattr(tokenizer, "eos_token_id", None)),
        "actual_model_dtype": _dtype(getattr(model, "dtype", None)),
        "actual_model_dtype_unavailable_reason": None
        if _dtype(getattr(model, "dtype", None))
        else "Model exposes no recognized dtype",
        "last_token_id": last_token,
        "ended_with_eos": ended,
        "ended_with_eos_unavailable_reason": None
        if ended is not None
        else "Configured EOS or final token unavailable",
        "output_token_limit_reached": output_limit,
        "sequence_limit_reached": sequence_hit,
        "termination_evidence": evidence,
        "native_stop_reason": None,
        "native_stop_reason_unavailable_reason": (
            "Native generate path does not expose a stop reason; final token/limits are evidence only"
        ),
    }
