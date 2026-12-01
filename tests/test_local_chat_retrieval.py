"""Laptop-serving retrieval regressions; no network, model loading or gold input."""
import copy
import unittest

from editguard_chat.examples import india_catalogue
from editguard_chat.local_retrieval import LocalIterativeFactContext
from editguard_chat.qwen_local import LocalQwen, prompt_messages, resolve_linked_question


def fact(identifier, question, answer, *, status="active"):
    return {"id": identifier, "question": question, "answer": answer,
            "scope": question.rstrip("?"), "source": "Controlled fictional regression fixture",
            "version": 1, "status": status}


class LocalChatRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.retriever = LocalIterativeFactContext()
        self.india = fact("india", "capital of india", "tamil nadu")
        self.pakistan = fact("pakistan", "capital of pakistan", "Islamabad")

    def selected(self, query, facts):
        return self.retriever.rank(query, facts)["selected"]

    def test_greeting_and_other_country_are_not_supplied_the_only_india_fact(self):
        for query in ("hello", "hello!", "capital of pakistan", "capital of nepal"):
            with self.subTest(query=query):
                route = self.retriever.rank(query, [self.india])
                self.assertFalse(route["accepted"])
                self.assertEqual(route["selected"], [])
                self.assertEqual(route["reason"], "no_qualified_question_anchor")
        direct = self.selected("what is the capital of india?", [self.india])
        self.assertEqual([row["id"] for row in direct], ["india"])

    def test_other_country_with_its_own_fact_does_not_fill_with_india(self):
        route = self.selected("capital of pakistan", [self.india, self.pakistan])
        self.assertEqual([row["id"] for row in route], ["pakistan"])
        self.assertEqual(self.selected("How is the weather?", [self.india, self.pakistan]), [])

    def test_missing_dependency_is_not_invented_and_added_dependency_can_be_followed(self):
        question = "who is the cm of capital of india?"
        missing = self.selected(question, [self.india])
        self.assertEqual([row["id"] for row in missing], ["india"])
        contact = fact("tn-cm", "Who is the chief minister of Tamil Nadu?", "Fictional Leader")
        unrelated = fact("other", "Who is the chief minister of Kerala?", "Other Person")
        linked = self.selected(question, [self.india, contact, unrelated])
        self.assertEqual([row["id"] for row in linked], ["india", "tn-cm"])
        self.assertEqual([row["id"] for row in self.selected(
            "neighbouring states of capital of india", [self.india])], ["india"])

    def test_withdrawn_facts_and_dependencies_are_ineligible(self):
        withdrawn = {**self.india, "status": "withdrawn"}
        self.assertEqual(self.selected("capital of india", [withdrawn]), [])
        contact = fact("tn-cm", "Who is the chief minister of Tamil Nadu?", "Fictional Leader", status="withdrawn")
        self.assertEqual([row["id"] for row in self.selected(
            "who is the cm of capital of india?", [self.india, contact])], ["india"])

    def test_kaveri_direct_and_three_hop_initial_updated_and_rollback_support(self):
        example = india_catalogue()
        for state, required in (("initial_facts", {1, 2, 8}),
                                ("current_facts", {1, 3, 9}),
                                ("initial_facts", {1, 2, 8})):
            rows = [{**row, "status": "active", "version": 1}
                    for row in example["world"][state]]
            before = copy.deepcopy(rows)
            direct = self.selected(example["questions"][0], rows)
            self.assertIn("india-demo-001-f1", {row["id"] for row in direct})
            chain = self.selected(example["questions"][2], rows)
            with self.subTest(state=state):
                self.assertTrue({"india-demo-001-f" + str(index) for index in required}
                                .issubset(row["id"] for row in chain), [row["id"] for row in chain])
                self.assertLessEqual(len(chain), 4)
                self.assertEqual(len({row["id"] for row in chain}), len(chain))
                self.assertEqual(rows, before)

    def test_one_token_fact_question_uses_its_single_token_and_evidence_is_explicit(self):
        row = fact("short", "Kaveri?", "A fictional service")
        route = self.retriever.rank("Tell me about Kaveri", [row])
        self.assertTrue(route["accepted"])
        self.assertEqual(route["method"], "local_question_anchored_iterative_memory")
        self.assertFalse(route["score_is_probability"])
        self.assertIsNone(route["threshold"])
        self.assertFalse(route["fills_unmatched_context_slots"])
        self.assertEqual(route["selection_k"], 4)
        self.assertEqual(self.selected("hello", [row]), [])

    def test_active_conflict_validation_remains_in_force(self):
        conflict = {**self.india, "id": "conflict", "answer": "Different city"}
        route = self.retriever.rank("capital of india", [self.india, conflict])
        self.assertTrue(route["clarification_required"])
        self.assertFalse(route["accepted"])
        self.assertEqual(route["selected"], [])

    def test_missing_explicit_dependency_requests_support_without_generation(self):
        runtime = LocalQwen.__new__(LocalQwen)
        question = "neighbouring states of the capital of India"
        result = runtime.answer_with_facts(question, [self.india], [])
        self.assertEqual(result["generation_kind"], "deterministic_clarification")
        self.assertEqual(result["format"]["resolved_question"], "neighbouring states of tamil nadu")
        self.assertNotIn("generation", result)

    def test_resolved_exact_dependency_adds_grounded_prompt_and_drops_stale_history(self):
        cm = fact("tn-cm", "Who is the chief minister of Tamil Nadu?", "Fictional Leader")
        question = "Who is the chief minister of the capital of India?"
        facts = [self.india, cm]
        resolved = resolve_linked_question(question, facts)
        self.assertEqual(resolved, "Who is the chief minister of tamil nadu")
        history = [{"role": "assistant", "content": "Old, conflicting answer."}]
        messages = prompt_messages(question, facts, history, resolved_question=resolved)
        self.assertEqual([row["role"] for row in messages], ["system", "user"])
        self.assertIn("Approved fact 2 directly answers", messages[-1]["content"])
        self.assertIn(question, messages[-1]["content"])
        self.assertIn(resolved, messages[-1]["content"])
        self.assertIsNone(resolve_linked_question("What is the capital of India?", facts))


if __name__ == "__main__":
    unittest.main()
