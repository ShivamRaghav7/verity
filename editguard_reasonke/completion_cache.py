"""Process-local reuse of complete results for exactly identical model inputs.

``CompletionCache.get(request, placement)`` returns a defensive copy with
``generation.cache_hit=True``, or ``None``. ``store(...)`` returns whether a
complete result was retained. The caller validates requests, owns the inference
lock, and keeps its checkpoint and generation settings constant for this cache's
lifetime. This cache performs no inference, disk I/O, semantic matching or fact
normalization. Fact/history order and every supplied field participate in the key.

Cached timing and resource fields describe the original model execution; a cache
hit is explicitly marked and must not be counted as a fresh generation benchmark.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import json
import math
import re


_ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_ANSWER_TAG = re.compile(r"<\s*/?\s*answer\b", re.IGNORECASE)


def _key(request, placement):
    # Object-key ordering has no prompt meaning. JSON arrays retain their exact
    # order, and strings retain case, whitespace, punctuation and all fact data.
    return json.dumps([request, placement], ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _complete(request, result):
    if not isinstance(result, dict):
        return False
    content, raw = result.get("content"), result.get("raw_output")
    formatting, generation = result.get("format"), result.get("generation")
    if (not isinstance(content, str) or not content.strip()
            or content.strip().casefold() == "unknown" or not isinstance(raw, str)
            or not isinstance(formatting, dict) or not isinstance(generation, dict)):
        return False
    if (formatting.get("answer_tag_found") is not True
            or formatting.get("multiple_answer_tags") is not False
            or formatting.get("raw_fallback") is not False
            or generation.get("token_budget_reached") is not False
            or generation.get("time_budget_reached") is not False):
        return False
    blocks = _ANSWER_BLOCK.findall(raw)
    # Counting all answer-like tags catches an intact block followed by an
    # unfinished second block, even if an upstream extractor found one answer.
    if (len(blocks) != 1 or len(_ANSWER_TAG.findall(raw)) != 2
            or not blocks[0].strip() or blocks[0].strip() != content.strip()):
        return False
    if not isinstance(request, dict) or type(request.get("max_new_tokens")) is not int:
        return False
    cap = request["max_new_tokens"]
    if cap < 1:
        return False
    if "output_tokens" in generation or "max_new_tokens" in generation:
        count, recorded_cap = generation.get("output_tokens"), generation.get("max_new_tokens")
        if (type(count) is not int or type(recorded_cap) is not int
                or recorded_cap != cap or not 0 < count < cap):
            return False
    if "seconds" in generation or "time_budget_seconds" in generation:
        seconds, time_cap = generation.get("seconds"), generation.get("time_budget_seconds")
        if (not _number(seconds) or not _number(time_cap)
                or not 0 <= seconds < time_cap):
            return False
    return True


class CompletionCache:
    """Bounded in-memory LRU; call under the runtime's existing inference lock."""

    def __init__(self, max_entries=64):
        if type(max_entries) is not int or max_entries < 0:
            raise ValueError("max_entries must be a nonnegative integer")
        self.max_entries = max_entries
        self._entries = OrderedDict()

    def get(self, request, placement):
        if not self.max_entries:
            return None
        try:
            key = _key(request, placement)
        except (TypeError, ValueError):
            return None
        if key not in self._entries:
            return None
        self._entries.move_to_end(key)
        result = deepcopy(self._entries[key])
        result["generation"]["cache_hit"] = True
        return result

    def store(self, request, placement, result):
        if not self.max_entries or not _complete(request, result):
            return False
        try:
            key = _key(request, placement)
            # Runtime output must remain finite JSON, including metadata not
            # inspected by _complete. Do not retain arbitrary Python objects.
            json.dumps(result, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return False
        self._entries[key] = deepcopy(result)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return True

    def clear(self):
        self._entries.clear()

    def __len__(self):
        return len(self._entries)
