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

from .completion_cache import CompletionCache
from .runtime import MODEL_ID, MODEL_REVISION, ReasonKERuntime, RuntimeErrorBase, validate_request
from .server import make_server

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/reasonke-model.json"
CUDA_MARGIN_BYTES = 96 * 1024**2


class LaptopReasonKE(ReasonKERuntime):
    """Keep the Colab generation path with memory-aware FP16 projection."""

    def __init__(self, manifest_path, *, prefer_cuda_head=True, reuse_completions=True):
        super().__init__(manifest_path)
        self._prefer_cuda_head = prefer_cuda_head
        self._cache_capacity = 64 if reuse_completions else 0
        self._completion_cache = CompletionCache(self._cache_capacity)
        self._request_lock = threading.Lock()
        self._projection_device = "cpu"
        self._embedding_device = "cuda"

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
        # Exchange the two similarly sized, unquantized FP16 tables. Staging
        # sparse input lookups moves far less data than projecting the full
        # vocabulary on the CPU for every decoding step.
        placement = {"model.embed_tokens": "cpu", "model.layers": 0, "model.norm": 0,
                     "model.rotary_emb": 0, "lm_head": 0} if self._prefer_cuda_head else {"model": 0, "lm_head": "cpu"}
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id, **pinned, use_safetensors=True, quantization_config=quantization,
            dtype=torch.float16, device_map=placement,
            attn_implementation="sdpa",
        ).eval()
        if model.config._commit_hash != self.model_revision:
            raise RuntimeErrorBase("The loaded checkpoint does not match the pinned ReasonKE revision.", 503)
        if model.get_output_embeddings().weight.dtype != torch.float16:
            raise RuntimeErrorBase("The output projection must retain its FP16 weights.", 503)

        # Keep the offloaded table in RAM during generation. Accelerate's
        # default offload would copy the whole table to CUDA every step.
        cpu_table = model.get_input_embeddings() if self._prefer_cuda_head else model.get_output_embeddings()
        remove_hook_from_module(cpu_table)
        if cpu_table.weight.device.type != "cpu" or cpu_table.weight.dtype != torch.float16:
            raise RuntimeErrorBase("The offloaded table must be resident in CPU memory in FP16.", 503)
        add_hook_to_module(cpu_table, AlignDevicesHook(execution_device="cpu", io_same_device=True))
        if self._prefer_cuda_head:
            self._projection_device = "cuda"
            self._embedding_device = "cpu"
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
            "device_placement": self._placement_description(),
            "completion_cache_capacity": self._cache_capacity,
            "cpu_threads": torch.get_num_threads(),
        }

    def _placement_description(self):
        return (f"CUDA decoder, {self._embedding_device.upper()} FP16 token embeddings, "
                f"{self._projection_device.upper()} FP16 output projection")

    def _use_cpu_head(self):
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module, remove_hook_from_module

        head = self.model.get_output_embeddings()
        remove_hook_from_module(head)
        head.to("cpu")
        add_hook_to_module(head, AlignDevicesHook(execution_device="cpu", io_same_device=True))
        self.model.hf_device_map["lm_head"] = "cpu"
        self._projection_device = "cpu"
        self.hardware["device_placement"] = self._placement_description()
        self.torch.cuda.empty_cache()

    def _request_fits_cuda(self, request):
        prompt = self.tokenizer.apply_chat_template(
            self.build_messages(request), tokenize=False, add_generation_prompt=True
        )
        input_count = len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if input_count > self.manifest["max_input_tokens"]:
            raise RuntimeErrorBase("Context exceeds the fixed token budget; reduce history or facts", 413)
        config = self.model.config
        head_size = config.hidden_size // config.num_attention_heads
        # Two FP16 tensors (key and value) per layer and KV head.
        kv_bytes = (4 * config.num_hidden_layers * config.num_key_value_heads * head_size *
                    (input_count + request["max_new_tokens"]))
        cuda = self.torch.cuda
        idle_allocator = max(0, cuda.memory_reserved(0) - cuda.memory_allocated(0))
        return cuda.mem_get_info(0)[0] + idle_allocator >= kv_bytes + CUDA_MARGIN_BYTES

    def generate(self, payload):
        request = validate_request(payload, self.manifest["max_new_tokens"])
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeErrorBase("The model is busy; retry after the current request", 409)
        try:
            cached = self._completion_cache.get(request, self._placement_description())
            if cached is not None:
                return cached
            if self._projection_device == "cuda" and not self._request_fits_cuda(request):
                self._use_cpu_head()
            try:
                output = super().generate(request)
            except RuntimeErrorBase as exc:
                if self._projection_device != "cuda" or not isinstance(exc.__cause__, self.torch.cuda.OutOfMemoryError):
                    raise
                output = None
            if output is None:
                # Retry the exact same input with the same weights after a
                # memory allocation failure. Answer contents cannot trigger a retry.
                self._use_cpu_head()
                output = super().generate(request)
            output["generation"].update(cache_hit=False, output_projection_device=self._projection_device)
            self._completion_cache.store(request, self._placement_description(), output)
            return output
        finally:
            self._request_lock.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Cache the pinned checkpoint and exit")
    parser.add_argument("--port", type=int, default=8016)
    parser.add_argument("--storage", type=Path, default=ROOT / "runtime/verity-reasonke")
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="Generate every response for a fresh timing run")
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

    runtime = LaptopReasonKE(MANIFEST, reuse_completions=not args.no_cache)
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
