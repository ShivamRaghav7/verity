"""Offline Qwen inference for the local Verity demonstration."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

from editguard_benchmark.retrieval import tokens

from .backend import ModelError

CHECKPOINT = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/instruction-model.json").read_text(encoding="utf-8")
)
MODEL_ID = CHECKPOINT["model_id"]
MODEL_REVISION = CHECKPOINT["revision"]
MAX_INPUT_TOKENS = 4096
MAX_NEW_TOKENS = 96
SYSTEM = """You are Verity, a concise conversational assistant.
Answer ordinary questions naturally when approved facts are absent or irrelevant.
In a turn with approved facts, treat the facts as authoritative data for their
specified subject, relation, version and tier. An approved fact may describe a
hypothetical scenario. Answer within that scenario, and give only the requested
value for a short factual question. Use the latest approved facts over old
conversation answers or your background knowledge for that scope.
For a connected question, follow the entity in one fact's answer to the fact
about that entity. Return UNKNOWN if the answer depends on a missing link in
the approved scenario. Do not invent a supporting fact or claim verification."""


def resolve_linked_question(question, facts):
    """Resolve an explicit “of [approved fact question]” reference."""
    rewrites = set()
    for fact in facts:
        phrase = fact["question"].strip().rstrip("?.!")
        if len(tokens(phrase)) < 2:
            continue
        joined = r"\s+".join(re.escape(part) for part in phrase.split())
        match = re.search(r"\bof\s+(?:the\s+)?" + joined + r"\s*[?.!]*$", question, re.IGNORECASE)
        if match and tokens(question[:match.start()]):
            rewrites.add(question[:match.start()] + "of " + fact["answer"].strip().rstrip("?.!"))
    return next(iter(rewrites)) if len(rewrites) == 1 else None


def prompt_messages(question, facts, history, *, resolved_question=None):
    if not facts:
        return [{"role": "system", "content": SYSTEM}, *history, {"role": "user", "content": question}]
    # Keep provenance in the UI. Attach the actual supplied facts to this turn,
    # where stale dialogue cannot masquerade as the current memory.
    context = [{key: row[key] for key in ("question", "answer", "scope")} for row in facts]
    query_tokens = tokens(resolved_question or question)
    matching = [i for i, row in enumerate(facts, 1) if query_tokens and query_tokens == tokens(row["question"])]
    instruction = ""
    if len(matching) == 1:
        history = []
        instruction = (f"Approved fact {matching[0]} directly answers this question within the approved scenario. "
                       "Return that fact's answer value alone.\n")
    resolved = "\n\n[Resolved question in this scenario]\n" + resolved_question if resolved_question else ""
    content = ("[Approved facts in numbered order, starting at 1]\n" + json.dumps(context, ensure_ascii=False) +
               "\n\n" + instruction + "[Question]\n" + question + resolved)
    return [{"role": "system", "content": SYSTEM}, *history, {"role": "user", "content": content}]


class LocalQwen:
    model = MODEL_ID
    model_origin = "Pinned upstream Qwen2.5-7B-Instruct benchmark checkpoint, local inference configuration"
    method = "Local Qwen2.5-7B-Instruct with approved fact memory. Corrections update memory while weights stay fixed."
    without_context_notice = "The same local Qwen2.5-7B-Instruct checkpoint answered without supplied corrections."
    separate_grounded_history = True

    @staticmethod
    def iterative_retriever():
        from .local_retrieval import LocalIterativeFactContext

        return LocalIterativeFactContext()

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
        resolved = resolve_linked_question(question, facts)
        if resolved and len(facts) == 1:
            return {"content": "I found the approved edit. To answer the rest, I need a supporting fact for “" +
                                resolved.rstrip("?.!") + "?”",
                    "generation_kind": "deterministic_clarification",
                    "format": {"requires_support": True, "resolved_question": resolved}}
        started = time.perf_counter()
        while True:
            messages = prompt_messages(question, facts, history, resolved_question=resolved)
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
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
        abstained = raw.strip(".").strip().casefold() == "unknown"
        content = raw
        if abstained:
            content = ("I couldn’t answer from the approved facts for this question." if facts else
                       "I don’t have enough information to answer that.")
        output_format = {"verified": False, "abstained": abstained}
        if resolved:
            output_format["resolved_question"] = resolved
        return {"content": content, "raw_output": raw, "format": output_format, "generation": {
            "model": MODEL_ID, "revision": MODEL_REVISION, "device": self.device,
            "quantization": "nf4_double_quant", "decoding": "greedy", "input_tokens": input_tokens,
            "output_tokens": len(tokens), "history_messages": len(messages) - 2,
            "generation_seconds": time.perf_counter() - started,
        }}


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    print(snapshot_download(
        repo_id=MODEL_ID, revision=MODEL_REVISION, max_workers=4,
        allow_patterns=["config.json", "generation_config.json", "model*.safetensors",
                        "model.safetensors.index.json", "merges.txt", "tokenizer.json",
                        "tokenizer_config.json", "vocab.json"],
    ))
