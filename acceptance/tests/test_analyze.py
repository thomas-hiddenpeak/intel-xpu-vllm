from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]
MODULE_PATH = REPOSITORY / "acceptance" / "analyze.py"
SPEC = importlib.util.spec_from_file_location("release_acceptance_analyze", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
analyze = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = analyze
SPEC.loader.exec_module(analyze)


class AcceptanceAnalyzerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.thresholds, cls.golden = analyze.load_contracts(
            REPOSITORY / "acceptance" / "thresholds.json",
            REPOSITORY / "acceptance" / "golden-quality.json",
        )

    def test_stable_recent_performance_passes(self) -> None:
        runs = [
            {"status": "pass", "output_throughput_tok_s": value}
            for value in (28.2431, 28.3538, 28.2966)
        ]
        result = analyze.evaluate_performance_aggregate(
            runs, self.thresholds["performance"]
        )
        self.assertEqual(result["status"], "pass")
        self.assertAlmostEqual(result["median_output_throughput_tok_s"], 28.2966)

    def test_slow_outlier_fails_performance_gate(self) -> None:
        runs = [
            {"status": "pass", "output_throughput_tok_s": value}
            for value in (20.0, 28.3, 28.4)
        ]
        result = analyze.evaluate_performance_aggregate(
            runs, self.thresholds["performance"]
        )
        self.assertEqual(result["status"], "fail")

    def test_mtp2_counter_conservation(self) -> None:
        before = {
            name: 0.0 for name in self.thresholds["mtp"]["required_counters"]
        }
        after = {
            "vllm:spec_decode_num_drafts_total": 578.0,
            "vllm:spec_decode_num_draft_tokens_total": 1156.0,
            "vllm:spec_decode_num_accepted_tokens_total": 821.0,
            "vllm:prompt_tokens_total": 5632.0,
            "vllm:generation_tokens_total": 1408.0,
        }
        result = analyze.evaluate_mtp_counters(before, after, self.thresholds["mtp"])
        self.assertEqual(result["status"], "pass")
        self.assertAlmostEqual(result["exact_acceptance"], 821 / 1156)

        after["vllm:spec_decode_num_draft_tokens_total"] = 1155.0
        failed = analyze.evaluate_mtp_counters(before, after, self.thresholds["mtp"])
        self.assertEqual(failed["status"], "fail")

    def test_correct_to_wrong_is_detected(self) -> None:
        items = self.golden["datasets"]["arc"]["items"]
        candidate = {item["index"]: dict(item) for item in items}
        first_correct = next(item for item in candidate.values() if item["acc"] == 1)
        first_correct["acc"] = 0
        _, counts = analyze.compare_quality_items(items, candidate, "arc")
        self.assertEqual(counts["correct_to_wrong"], 1)

    def test_identity_change_fails_closed(self) -> None:
        items = self.golden["datasets"]["ceval"]["items"]
        candidate = {item["index"]: dict(item) for item in items}
        candidate[0]["prompt_sha256"] = "0" * 64
        with self.assertRaises(analyze.ContractError):
            analyze.compare_quality_items(items, candidate, "ceval")


if __name__ == "__main__":
    unittest.main()
