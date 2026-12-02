"""Check retry and cache behavior without loading the model."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from editguard_reasonke.laptop import MANIFEST, LaptopReasonKE
from editguard_reasonke.runtime import ReasonKERuntime, RuntimeErrorBase


class TestLaptopDispatch(unittest.TestCase):
    def setUp(self):
        self.runtime = LaptopReasonKE(MANIFEST)
        self.runtime._projection_device = "cuda"
        self.runtime._embedding_device = "cpu"
        self.request = {"question": "Who owns Kaveri?", "facts": [], "history": [], "max_new_tokens": 32}
        self.response = {
            "raw_output": "<answer>Platform Team</answer>",
            "content": "Platform Team",
            "format": {"answer_tag_found": True, "multiple_answer_tags": False, "raw_fallback": False},
            "generation": {"token_budget_reached": False, "time_budget_reached": False},
        }

    def test_identical_request_reuses_completion_without_another_model_call(self):
        with patch.object(self.runtime, "_request_fits_cuda", return_value=True), \
                patch.object(ReasonKERuntime, "generate", return_value=self.response) as generate:
            first = self.runtime.generate(self.request)
            second = self.runtime.generate(self.request)
        generate.assert_called_once_with(self.request)
        self.assertFalse(first["generation"]["cache_hit"])
        self.assertTrue(second["generation"]["cache_hit"])
        self.assertEqual(first["raw_output"], second["raw_output"])

    def test_cuda_oom_retries_identical_request_with_cpu_projection(self):
        class AllocationError(RuntimeError):
            pass

        error = RuntimeErrorBase("Model inference failed", 502)
        error.__cause__ = AllocationError("Out of memory")
        self.runtime.torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=AllocationError))

        def switch():
            self.runtime._projection_device = "cpu"

        with patch.object(self.runtime, "_request_fits_cuda", return_value=True), \
                patch.object(self.runtime, "_use_cpu_head", side_effect=switch) as use_cpu, \
                patch.object(ReasonKERuntime, "generate", side_effect=[error, self.response]) as generate:
            result = self.runtime.generate(self.request)
        use_cpu.assert_called_once()
        self.assertEqual([call.args[0] for call in generate.call_args_list], [self.request, self.request])
        self.assertEqual(result["generation"]["output_projection_device"], "cpu")
        self.assertFalse(result["generation"]["cache_hit"])

    def test_other_inference_errors_do_not_retry(self):
        self.runtime.torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=MemoryError))
        with patch.object(self.runtime, "_request_fits_cuda", return_value=True), \
                patch.object(self.runtime, "_use_cpu_head") as use_cpu, \
                patch.object(ReasonKERuntime, "generate", side_effect=RuntimeErrorBase("Model failed", 502)) as generate:
            with self.assertRaisesRegex(RuntimeErrorBase, "Model failed"):
                self.runtime.generate(self.request)
        generate.assert_called_once()
        use_cpu.assert_not_called()


if __name__ == "__main__":
    unittest.main()
