"""Question-anchored retrieval for the laptop's conversational demonstration.

The completed benchmark retrievers intentionally return a fixed context budget,
even when all lexical scores are zero. That policy is preserved in its original
modules. This serving-only policy requires a lexical question anchor before
supplying a correction, then follows matching answer-to-question links without
filling spare slots with unrelated records. It is a heuristic, not calibrated
applicability or a guarantee that the model follows a correction correctly.
"""
from __future__ import annotations

from editguard_benchmark.retrieval import rank, tokens
from editguard_depth.retrieval import DEFAULT_K, EXPANSION_ROUNDS, SEED_COUNT

from .backend import ModelError
from .reasonke_backend import ApprovedFactContext, MAX_FACT_CHARACTERS


def _question_tokens(row):
    # Reuse the declared tokenizer's stop words. Do not inspect structured entity,
    # relation or scope identifiers, gold answers or expected support annotations.
    return set(tokens(row["question"]))


def _select_facts(question, facts, *, k=DEFAULT_K):
    query_tokens = set(tokens(question))
    qualified_ids = set()
    for row in facts:
        distinct = _question_tokens(row)
        required = min(2, len(distinct))
        if required and len(distinct & query_tokens) >= required:
            qualified_ids.add(row["id"])
    if not qualified_ids:
        return []
    selected = [row for row in rank(question, facts) if row["id"] in qualified_ids][:min(SEED_COUNT, k)]
    identities = {row["id"] for row in selected}
    frontier = " ".join(row["answer"] for row in selected)
    for _ in range(EXPANSION_ROUNDS):
        if not selected or len(selected) >= k:
            break
        frontier_tokens = set(tokens(frontier))
        remaining = [row for row in facts if row["id"] not in identities]
        matching = [row for row in rank(frontier, remaining)
                    if frontier_tokens & _question_tokens(row)]
        if not matching:
            break
        next_fact = matching[0]
        selected.append(next_fact)
        identities.add(next_fact["id"])
        frontier = next_fact["answer"]
    return selected


class LocalIterativeFactContext(ApprovedFactContext):
    """Up to four anchored approved facts; separate from frozen study policies."""

    method = "local_question_anchored_iterative_memory"
    max_memory_records = 200
    max_memory_characters = 1_000_000
    fact_limit = DEFAULT_K
    seed_count = SEED_COUNT
    expansion_rounds = EXPANSION_ROUNDS
    limitation = ("The laptop demo uses a question-overlap heuristic and follows matching links. "
                  "Similar wording can still be ambiguous. The frozen benchmarks use their recorded selectors.")

    def rank(self, question, corrections):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Retrieval question must be nonempty text")
        result = super().rank(question, corrections)
        if result.get("clarification_required"):
            return {**result, "context_policy": "iterative", "selection_k": self.fact_limit}
        active = result["selected"]
        selected = _select_facts(question, active, k=self.fact_limit)
        if sum(len(str(value)) for row in selected for value in row.values()) > MAX_FACT_CHARACTERS:
            raise ModelError("The selected facts exceed the model's 12,000-character context limit; "
                             "shorten their source or answer fields.")
        return {**result, "method": self.method, "selected": selected, "candidates": selected,
                "accepted": bool(selected), "reason": "local_anchored_fact_retrieval" if selected else
                "no_qualified_question_anchor" if active else "no_active_corrections",
                "context_policy": "iterative", "selection_k": self.fact_limit,
                "retrieval_seed_count": self.seed_count,
                "retrieval_expansion_rounds": self.expansion_rounds,
                "seed_question_overlap_rule": "at least min(2, distinctive question-token count)",
                "expansion_question_overlap_rule": "positive answer-frontier/question-token overlap",
                "fills_unmatched_context_slots": False,
                "notice": ("Question matches selected the initial facts. Answer text led to additional "
                           "linked facts when available. Sources do not verify generated prose." if selected else None),
                "memory_record_limit": self.max_memory_records, "supplied_fact_count": len(selected),
                "limitation": self.limitation}
