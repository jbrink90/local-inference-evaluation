"""Rescore the paired native and compact prompt experiment."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
sys.path.insert(0, str(ROOT / "suites" / "tool_contract"))
from benchmark import evaluate, parse_output
from fixtures import get_cases, get_tools


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_archive():
    seen = set()
    for line in (EVIDENCE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        require(name not in seen and (EVIDENCE / name).resolve().is_relative_to(EVIDENCE),
                f"Invalid checksum entry: {name}")
        seen.add(name)
        actual = sha256((EVIDENCE / name).read_bytes()).hexdigest()
        require(actual == expected, f"Checksum mismatch in {name}")
    files = {p.relative_to(EVIDENCE).as_posix() for p in EVIDENCE.rglob("*")
             if p.is_file() and p.name != "SHA256SUMS"}
    require(files == seen, "Incomplete archive manifest")
    require(load(EVIDENCE / "tool_contract" / "cases.json") == [asdict(c) for c in get_cases("standard")],
            "Current fixtures differ from the saved case definitions")


def check_tools(rows):
    cases = {case.id: case for case in get_cases("standard")}
    tools = get_tools(19)
    expected = {(key, rep, variant) for key in cases for rep in range(1, 6)
                for variant in ("native", "compact")}
    keys = [(r["case"], r["repetition"], r["variant"]) for r in rows]
    require(len(cases) == 24 and len(rows) == 240 and set(keys) == expected,
            "Incomplete or duplicated 24-case, five-repeat paired schedule")
    passes = Counter()
    called = 0
    for row in rows:
        case, variant = cases[row["case"]], row["variant"]
        require(row["catalog_size"] == 19 and row["expected_tool"] == case.tool,
                f"Fixture mismatch for {case.id}")
        require(row["response_error"] is False and row["raw_response_truncated"] is False,
                f"Missing or truncated evidence for {case.id}")
        message = {"content": row["raw_response_content"], "tool_calls": row["raw_tool_calls"]}
        parsed = parse_output(variant, {"choices": [{"message": message}]})
        scored = evaluate(case, parsed, tools)
        require(scored["passed"] is row["passed"], f"Saved grade differs from replay for {case.id}")
        passes[variant] += scored["passed"]
        if variant == "native" and parsed["kind"] == "tool":
            called += 1
    require(passes["native"] == 120 and called == 80, "Native tool contract baseline missed")
    return (f"Tools: {passes['native']}/120 native tests passed ({called} function requests, "
            f"{120 - called} correct abstentions). Compact strict: {passes['compact']}/120.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, help="Rescore a new 19-tool, five-repeat results.jsonl")
    args = parser.parse_args()
    try:
        if not args.tools:
            check_archive()
            print("Archive checksums match.")
            args.tools = EVIDENCE / "tool_contract" / "results.jsonl"
        if args.tools:
            rows = [json.loads(line) for line in args.tools.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            print(check_tools(rows))
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
