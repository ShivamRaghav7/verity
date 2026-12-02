"""Exact completion-cache contracts, with no model execution or GPU imports."""
from copy import deepcopy
import unittest

from editguard_reasonke.completion_cache import CompletionCache


def request():
    return {"question": "Where was MiraQuay invented?", "facts": [
        {"id": "fact-1", "question": "Who invented MiraQuay?", "answer": "Serin Moss",
         "scope": "MiraQuay v2", "source": "Controlled handbook"},
        {"id": "fact-2", "question": "Where does Serin Moss live?", "answer": "North Vale",
         "scope": "Serin Moss", "source": "Controlled handbook"}],
        "history": [{"role": "user", "content": "Tell me about MiraQuay."},
                    {"role": "assistant", "content": "It is a fictional instrument."}],
        "max_new_tokens": 96}


def result(answer="North Vale"):
    return {"content": answer,
        "raw_output": "<think>Test-only reasoning.</think><answer>" + answer + "</answer>",
        "format": {"answer_tag_found": True, "multiple_answer_tags": False,
                   "raw_fallback": False, "verified": False},
        "generation": {"cache_hit": False, "output_tokens": 20, "max_new_tokens": 96,
                       "seconds": 1.5, "time_budget_seconds": 120.,
                       "token_budget_reached": False, "time_budget_reached": False,
                       "fact_ids": ["fact-1", "fact-2"]}}


class CompletionCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = CompletionCache()
        self.request = request()
        self.placement = {"decoder": "cuda:0", "output_head": "cpu", "dtype": "float16"}

    def test_reuses_only_exact_whole_request_and_marks_cache_hit(self):
        fresh = result()
        self.assertIsNone(self.cache.get(self.request, self.placement))
        self.assertTrue(self.cache.store(self.request, self.placement, fresh))
        cached = self.cache.get(deepcopy(self.request), deepcopy(self.placement))
        self.assertEqual(cached["content"], fresh["content"])
        self.assertTrue(cached["generation"]["cache_hit"])
        self.assertFalse(fresh["generation"]["cache_hit"])
        self.assertFalse(cached["format"]["verified"])
        self.assertEqual(cached["generation"]["seconds"], 1.5)

    def test_every_fact_field_and_fact_order_changes_identity(self):
        self.cache.store(self.request, self.placement, result())
        for field in ("id", "question", "answer", "scope", "source"):
            changed = deepcopy(self.request)
            changed["facts"][0][field] += " changed"
            with self.subTest(field=field):
                self.assertIsNone(self.cache.get(changed, self.placement))
        reordered = deepcopy(self.request)
        reordered["facts"].reverse()
        self.assertIsNone(self.cache.get(reordered, self.placement))
        self.assertIsNone(self.cache.get({**self.request, "facts": self.request["facts"][:1]}, self.placement))

    def test_history_role_content_and_order_are_part_of_key(self):
        self.cache.store(self.request, self.placement, result())
        for change in ("content", "role", "order", "absent"):
            changed = deepcopy(self.request)
            if change == "order":
                changed["history"].reverse()
            elif change == "absent":
                changed["history"] = []
            else:
                changed["history"][0][change] = "different"
            with self.subTest(change=change):
                self.assertIsNone(self.cache.get(changed, self.placement))

    def test_question_text_generation_cap_and_placement_are_not_normalized(self):
        self.cache.store(self.request, self.placement, result())
        for question in (self.request["question"].upper(), " " + self.request["question"],
                         self.request["question"] + " "):
            self.assertIsNone(self.cache.get({**self.request, "question": question}, self.placement))
        self.assertIsNone(self.cache.get({**self.request, "max_new_tokens": 97}, self.placement))
        self.assertIsNone(self.cache.get(self.request, {**self.placement, "output_head": "cuda:0"}))
        self.assertIsNone(self.cache.get(self.request, {**self.placement, "dtype": "float32"}))

    def test_rollback_to_exact_facts_and_history_reuses_original_completion(self):
        self.cache.store(self.request, self.placement, result())
        revised = deepcopy(self.request)
        revised["facts"][1]["answer"] = "South Vale"
        self.assertIsNone(self.cache.get(revised, self.placement))
        self.assertTrue(self.cache.store(revised, self.placement, result("South Vale")))
        restored = deepcopy(self.request)
        self.assertEqual(self.cache.get(restored, self.placement)["content"], "North Vale")

    def test_raw_fallback_empty_unknown_and_multiple_or_incomplete_tags_are_rejected(self):
        cases = []
        for answer in ("", "   ", "UNKNOWN", "unknown"):
            cases.append(result(answer))
        for raw in ("Plain response", "<answer>North Vale", "<answer></answer>",
                    "<answer>A</answer><answer>B</answer>",
                    "<answer>North Vale</answer><answer>unfinished",
                    "<answer>North Vale</answer><answer", "<answer attr='x'>North Vale</answer>"):
            changed = result()
            changed["raw_output"] = raw
            cases.append(changed)
        for field, value in (("raw_fallback", True), ("multiple_answer_tags", True), ("answer_tag_found", False)):
            changed = result()
            changed["format"][field] = value
            cases.append(changed)
        changed = result()
        changed["content"] = "A value absent from its answer block"
        cases.append(changed)
        for index, incomplete in enumerate(cases):
            with self.subTest(case=index):
                self.assertFalse(self.cache.store(self.request, self.placement, incomplete))
        self.assertEqual(len(self.cache), 0)

    def test_capped_output_and_missing_completion_flags_are_rejected(self):
        cases = []
        for flag in ("token_budget_reached", "time_budget_reached"):
            for missing in (False, True):
                changed = result()
                if missing:
                    del changed["generation"][flag]
                else:
                    changed["generation"][flag] = True
                cases.append(changed)
        for values in ({"output_tokens": 96}, {"max_new_tokens": 95},
                       {"seconds": 120.}, {"seconds": -1.}, {"time_budget_seconds": 0.}):
            changed = result()
            changed["generation"].update(values)
            cases.append(changed)
        for index, incomplete in enumerate(cases):
            with self.subTest(case=index):
                self.assertFalse(self.cache.store(self.request, self.placement, incomplete))

    def test_stored_and_returned_nested_values_are_defensive_copies(self):
        fresh = result()
        self.cache.store(self.request, self.placement, fresh)
        fresh["content"] = "mutated caller result"
        fresh["generation"]["fact_ids"].append("mutated")
        first = self.cache.get(self.request, self.placement)
        self.assertEqual(first["content"], "North Vale")
        self.assertEqual(first["generation"]["fact_ids"], ["fact-1", "fact-2"])
        first["content"] = "mutated returned result"
        first["generation"]["fact_ids"].clear()
        second = self.cache.get(self.request, self.placement)
        self.assertEqual(second["content"], "North Vale")
        self.assertEqual(second["generation"]["fact_ids"], ["fact-1", "fact-2"])
        changed = deepcopy(self.request)
        self.cache.store(changed, self.placement, result())
        changed["facts"][0]["answer"] = "caller mutated request after storage"
        self.assertIsNotNone(self.cache.get(self.request, self.placement))

    def test_lru_eviction_refresh_on_hit_and_clear(self):
        cache = CompletionCache(2)
        a, b, c = ({**self.request, "question": question} for question in ("A", "B", "C"))
        cache.store(a, self.placement, result())
        cache.store(b, self.placement, result())
        cache.get(a, self.placement)
        cache.store(c, self.placement, result())
        self.assertIsNone(cache.get(b, self.placement))
        self.assertIsNotNone(cache.get(a, self.placement))
        self.assertIsNotNone(cache.get(c, self.placement))
        self.assertEqual(len(cache), 2)
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertIsNone(cache.get(a, self.placement))

    def test_zero_disables_cache_and_instances_do_not_share_completions(self):
        disabled = CompletionCache(0)
        self.assertFalse(disabled.store(self.request, self.placement, result()))
        self.assertIsNone(disabled.get(self.request, self.placement))
        self.assertEqual(len(disabled), 0)
        self.cache.store(self.request, self.placement, result())
        self.assertIsNone(CompletionCache().get(self.request, self.placement))
        for bad in (-1, True, 1.5, "64", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CompletionCache(bad)

    def test_nonfinite_metadata_or_non_json_values_are_not_cached(self):
        for value in (float("nan"), float("inf"), object()):
            changed = result()
            changed["generation"]["extra"] = value
            self.assertFalse(self.cache.store(self.request, self.placement, changed))
        self.assertIsNone(self.cache.get(self.request, {"invalid": float("nan")}))


if __name__ == "__main__":
    unittest.main()
