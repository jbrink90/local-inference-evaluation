"""Exercise the proof checks without a server, gateway or weights."""
import json
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import EVIDENCE, check_archive, check_tools


class ToolEvidenceTest(unittest.TestCase):
    def test_archive(self):
        check_archive()
        check_tools(self.records())

    @staticmethod
    def records():
        path = EVIDENCE / "tool_contract" / "results.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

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

if __name__ == "__main__":
    unittest.main()
