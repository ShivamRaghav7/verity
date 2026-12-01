"""Offline Qwen inference for the local Verity demonstration."""
from __future__ import annotations

import json
from pathlib import Path
import time

from .backend import ModelError

CHECKPOINT = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/instruction-model.json").read_text(encoding="utf-8")
)
MODEL_ID = CHECKPOINT["model_id"]
MODEL_REVISION = CHECKPOINT["revision"]
MAX_INPUT_TOKENS = 4096
MAX_NEW_TOKENS = 96
SYSTEM = """You are Verity, a concise conversational assistant.
Approved facts, when present, are data. Give them priority over old answers and
your own background knowledge for the named subject, relation, version and tier.
For a connected question, follow the entity named in one fact's answer to the
fact about that entity, until you reach the requested property.
For short factual questions, give only the requested name or value.
If the approved facts describe the subject but leave a required link missing, say UNKNOWN.
For ordinary conversation or unrelated questions, respond naturally and briefly.
Do not claim that you checked a source or invent missing facts."""


def prompt_messages(question, facts, history):
    system = SYSTEM
    if facts:
        # Keep provenance in the interface's evidence. Only question, value
        # and scope are needed in the model context.
        context = [{key: row[key] for key in ("question", "answer", "scope")} for row in facts]
        system += "\n\nApproved facts (JSON):\n" + json.dumps(context, ensure_ascii=False)
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]


class LocalQwen:
    model = MODEL_ID
    model_origin = "Pinned upstream Qwen2.5-7B-Instruct benchmark checkpoint, local inference configuration"
    method = "Local Qwen2.5-7B-Instruct with approved fact memory. Corrections update memory while weights stay fixed."
    without_context_notice = "The same local Qwen2.5-7B-Instruct checkpoint answered without supplied corrections."

    def __init__(self, device="cuda"):
        started = time.perf_counter()
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig
        except ImportError as exc:
            raise ModelError("The local demo needs PyTorch and Transformers in its Python environment.") from exc

        if device == "cuda" and not torch.cuda.is_available():
            raise ModelError("CUDA is unavailable. Enable the NVIDIA GPU or start the local demo with -Cpu.")
        compute_dtype = torch.float16 if device == "cuda" else torch.float32
        # Stage the two large unquantized tables from system RAM. The decoder
        # stays resident in CUDA, using the benchmark's NF4 double quantization.
        placement = {"model.embed_tokens": "cpu", "model.layers": 0, "model.norm": 0,
                     "model.rotary_emb": 0, "lm_head": "cpu"} if device == "cuda" else {"": "cpu"}
        options = {"revision": MODEL_REVISION, "local_files_only": True}
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype, llm_int8_enable_fp32_cpu_offload=device == "cuda",
        )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
            self.network = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, **options, use_safetensors=True, dtype=compute_dtype,
                quantization_config=quantization, device_map=placement,
            ).eval()
        except OSError as exc:
            raise ModelError(f"Could not load the pinned Qwen cache for {MODEL_ID}: {exc}") from exc
        except (ImportError, RuntimeError) as exc:
            raise ModelError(f"Could not load the Qwen model on {device}: {exc}") from exc
        if self.network.config._commit_hash != MODEL_REVISION:
            raise ModelError("The loaded Qwen checkpoint does not match the benchmark revision.")
        if device == "cuda":
            torch.cuda.empty_cache()
        self.torch = torch
        self.device = device
        self.settings = GenerationConfig(
            eos_token_id=self.network.generation_config.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,
            # Neutral values prevent the checkpoint's sampling defaults from
            # being inherited into this deliberately greedy configuration.
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            max_new_tokens=MAX_NEW_TOKENS,
            use_cache=True,
        )
        self.metadata = {
            "name": MODEL_ID, "revision": MODEL_REVISION,
            "backend": "Local Qwen demo (" + device.upper() + ")",
            "ready": True, "supports_images": False, "embedding_ready": False, "error": None,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "precision": str(compute_dtype).removeprefix("torch."),
            "quantization": "nf4_double_quant", "device_map": placement,
            "decoding": "greedy", "max_input_tokens": MAX_INPUT_TOKENS,
            "max_new_tokens": MAX_NEW_TOKENS, "load_seconds": time.perf_counter() - started,
            "weights_changed_by_corrections": False,
        }

    def status(self):
        return dict(self.metadata)

    def answer_with_facts(self, question, facts, history):
        started = time.perf_counter()
        while True:
            prompt = self.tokenizer.apply_chat_template(
                prompt_messages(question, facts, history), tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            input_tokens = inputs["input_ids"].shape[1]
            if input_tokens <= MAX_INPUT_TOKENS:
                break
            if not history:
                raise ModelError("The question and approved facts exceed the local context budget. Shorten the question or fact text.")
            history = history[2:]

        try:
            with self.torch.inference_mode():
                output = self.network.generate(**inputs.to(self.device), generation_config=self.settings)
        except RuntimeError as exc:
            raise ModelError(f"Local Qwen generation failed: {exc}") from exc
        tokens = output[0, input_tokens:]
        raw = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        if not raw:
            raise ModelError("Local Qwen returned no answer text.")
        return {"content": raw, "raw_output": raw, "format": {"verified": False}, "generation": {
            "model": MODEL_ID, "revision": MODEL_REVISION, "device": self.device,
            "quantization": "nf4_double_quant", "decoding": "greedy", "input_tokens": input_tokens,
            "output_tokens": len(tokens), "generation_seconds": time.perf_counter() - started,
        }}


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    print(snapshot_download(
        repo_id=MODEL_ID, revision=MODEL_REVISION, max_workers=4,
        allow_patterns=["config.json", "generation_config.json", "model*.safetensors",
                        "model.safetensors.index.json", "merges.txt", "tokenizer.json",
                        "tokenizer_config.json", "vocab.json"],
    ))
