"""Import native candidate classes and run tiny CUDA operations; never load model weights."""

import contextlib
import importlib
import json
import os
import sys
import traceback


def main():
    candidate = sys.argv[1]
    result = {"schema_version": 1, "kind": "environment_smoke", "candidate": candidate,
              "status": "failed", "model_weights_loaded": False}
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
    )
    try:
        result["stage"] = "imports"
        with contextlib.redirect_stdout(sys.stderr):
            import torch

            if candidate == "parakeet":
                from nemo.collections.asr.models import ASRModel

                assert callable(ASRModel.restore_from)
            elif candidate == "qwen-asr":
                from qwen_asr import Qwen3ASRModel

                assert callable(Qwen3ASRModel.from_pretrained)
            else:
                transformers = importlib.import_module("transformers")
                names = {
                    "translategemma": ["AutoModelForImageTextToText", "AutoProcessor",
                                      "Gemma3ForConditionalGeneration"],
                    "eurollm": ["LlamaForCausalLM", "AutoTokenizer", "BitsAndBytesConfig"],
                    "omni": ["Qwen2_5OmniForConditionalGeneration", "Qwen2_5OmniProcessor",
                             "BitsAndBytesConfig"],
                }[candidate]
                for name in names:
                    getattr(transformers, name)
                if candidate == "omni":
                    from qwen_omni_utils import process_mm_info

                    assert callable(process_mm_info)
            result.update(
                imports="passed", torch=torch.__version__, cuda_runtime=torch.version.cuda,
                cuda_available=torch.cuda.is_available(),
            )
            result["stage"] = "cuda_tensor"
            result["cuda_tensor_sum"] = torch.ones(8, device="cuda").sum().item()
            result["gpu_name"] = torch.cuda.get_device_name()
            if candidate in {"eurollm", "omni"}:
                result["stage"] = "nf4_kernel"
                import bitsandbytes

                layer = bitsandbytes.nn.Linear4bit(
                    64, 64, bias=False, compute_dtype=torch.float16, quant_type="nf4",
                ).cuda()
                output = layer(torch.ones((1, 64), device="cuda", dtype=torch.float16))
                result["nf4_kernel_output_shape"] = list(output.shape)
                torch.cuda.synchronize()
        result.update(status="passed", stage="complete")
    except Exception as exc:  # noqa: BLE001 - retain native preparation failures as diagnostic evidence
        result.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
