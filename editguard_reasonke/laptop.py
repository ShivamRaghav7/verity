"""Serve the pinned ReasonKE checkpoint from local files on a 6 GB GPU."""
from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path
import platform
import secrets
import threading
import time

from .runtime import MODEL_ID, MODEL_REVISION, ReasonKERuntime, RuntimeErrorBase
from .server import make_server

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/reasonke-model.json"


class LaptopReasonKE(ReasonKERuntime):
    """Keep the Colab generation path and place the FP16 output head in RAM."""

    def load(self):
        if self.model is not None:
            return
        import torch
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module, remove_hook_from_module
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeErrorBase("The laptop ReasonKE runtime requires an available NVIDIA GPU.", 503)
        capability = torch.cuda.get_device_capability(0)
        self.torch = torch
        torch.set_num_threads(min(torch.get_num_threads(), 8))
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats(0)
        started = time.perf_counter()
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        pinned = {"revision": self.model_revision, "trust_remote_code": False, "local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **pinned)
        if not self.tokenizer.chat_template:
            raise RuntimeErrorBase("The pinned checkpoint is missing its chat template.", 503)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id, **pinned, use_safetensors=True, quantization_config=quantization,
            dtype=torch.float16, device_map={"model": 0, "lm_head": "cpu"},
            attn_implementation="sdpa",
        ).eval()
        if model.config._commit_hash != self.model_revision:
            raise RuntimeErrorBase("The loaded checkpoint does not match the pinned ReasonKE revision.", 503)

        # Accelerate normally copies an offloaded module's weights to CUDA on
        # each call. Execute the unchanged FP16 projection in system RAM and
        # transfer only the activation and logits at each decoding step.
        head = model.get_output_embeddings()
        remove_hook_from_module(head)
        if head.weight.device.type != "cpu" or head.weight.dtype != torch.float16:
            raise RuntimeErrorBase("The laptop output projection must be resident in CPU memory in FP16.", 503)
        add_hook_to_module(head, AlignDevicesHook(execution_device="cpu", io_same_device=True))

        torch.cuda.empty_cache()
        torch.cuda.synchronize(0)
        self.model = model
        self.load_seconds = time.perf_counter() - started
        properties = torch.cuda.get_device_properties(0)
        self.hardware = {
            "name": properties.name, "total_vram_bytes": properties.total_memory,
            "compute_capability": list(capability), "load_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "load_peak_reserved_bytes": torch.cuda.max_memory_reserved(0), "torch": torch.__version__,
            "cuda": torch.version.cuda, "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in ("transformers", "accelerate", "bitsandbytes")},
            "device_placement": "CUDA decoder and embeddings, CPU FP16 output projection",
            "cpu_threads": torch.get_num_threads(),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Cache the pinned checkpoint and exit")
    parser.add_argument("--port", type=int, default=8016)
    parser.add_argument("--storage", type=Path, default=ROOT / "runtime/verity-reasonke")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    if args.download:
        from huggingface_hub import snapshot_download

        print(snapshot_download(
            MODEL_ID, revision=MODEL_REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        ))
        return 0
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port between 1024 and 65535.")

    from editguard_chat.server import main as serve_website

    runtime = LaptopReasonKE(MANIFEST)
    print(f"Loading {MODEL_ID} from local files on your NVIDIA GPU...", flush=True)
    runtime.load()
    token = secrets.token_urlsafe(32)
    with make_server(runtime, token, port=0) as worker:
        thread = threading.Thread(target=worker.serve_forever, daemon=True)
        thread.start()
        os.environ["EDITGUARD_REASONKE_URL"] = f"http://127.0.0.1:{worker.server_port}"
        os.environ["EDITGUARD_REASONKE_TOKEN"] = token
        site_args = ["--backend", "reasonke", "--context-policy", "iterative",
                     "--port", str(args.port), "--storage", str(args.storage)]
        if args.open_browser:
            site_args.append("--open-browser")
        try:
            return serve_website(site_args)
        finally:
            worker.shutdown()
            thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
