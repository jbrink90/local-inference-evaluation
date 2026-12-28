"""Exercise the proof checks without a server, gateway or weights."""
import json
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import EVIDENCE, check_archive, check_delegation, check_gpu, check_tools, load


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.receipt = load(EVIDENCE / "delegation" / "receipt.json")

    def test_archive(self):
        check_archive()
        check_delegation(self.receipt)
        check_gpu(load(EVIDENCE / "gpu" / "results.json"))
        check_tools(self.records())

    @staticmethod
    def records():
        path = EVIDENCE / "tool_contract" / "results.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_duplicate_gpu_profile(self):
        rows = load(EVIDENCE / "gpu" / "results.json")
        rows[-1] = rows[0]
        with self.assertRaisesRegex(ValueError, "distinct"):
            check_gpu(rows)

    def test_missing_tool_repetition(self):
        rows = self.records()
        rows[-1] = rows[0]
        with self.assertRaisesRegex(ValueError, "schedule"):
            check_tools(rows)

    def test_rescore_arguments_even_when_record_says_pass(self):
        rows = self.records()
        row = next(r for r in rows if r["variant"] == "native" and r["case"] == "web_count")
        row["raw_tool_calls"][0]["function"]["arguments"] = '{"query":"RustingStrata","count":7}'
        with self.assertRaisesRegex(ValueError, "replay"):
            check_tools(rows)

    def test_hosted_worker(self):
        self.receipt["sessions"][1]["modelProvider"] = "openai"
        with self.assertRaisesRegex(ValueError, "local route"):
            check_delegation(self.receipt)

    def test_missing_worker(self):
        self.receipt["sessions"].pop()
        with self.assertRaisesRegex(ValueError, "distinct sessions"):
            check_delegation(self.receipt)

    def test_wrong_parent(self):
        self.receipt["sessions"][2]["parentSessionKey"] = "another-session"
        with self.assertRaisesRegex(ValueError, "parent"):
            check_delegation(self.receipt)

    def test_executive_fallback(self):
        self.receipt["executive"]["trace"]["fallbackUsed"] = True
        with self.assertRaisesRegex(ValueError, "fallback"):
            check_delegation(self.receipt)

    def test_incorrect_answer(self):
        self.receipt["executive"]["final"] = '{"ALPHA":55,"BETA":86}'
        with self.assertRaisesRegex(ValueError, "synthesis"):
            check_delegation(self.receipt)


if __name__ == "__main__":
    unittest.main()
