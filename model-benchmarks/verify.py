"""Check GPU and gateway records offline."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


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


def check_gpu(rows):
    fields = ("context", "kv", "batch", "flash", "graphs", "gpu_layers")
    profiles = {tuple(row[k] for k in fields) for row in rows}
    require(len(rows) == len(profiles) == 20, "Expected 20 distinct GPU configurations")
    for size in (8192, 16384, 32768, 65536):
        for kv in ("f16", "q8_0", "q4_0"):
            require((size, kv, 512, "on", True, "all") in profiles, f"Missing baseline {size}/{kv}")
    for i, row in enumerate(rows):
        require(row["status"] == "passed" and row["tool_pass"] is True, f"GPU check failed at row {i}")
        for length in ("short", "long"):
            for cache in ("cold", "warm"):
                prefix = f"{length}_{cache}_"
                require(row[prefix + "predicted_n"] == 128, f"Wrong output length at row {i}")
                for metric in ("wall_ms", "predicted_per_second", "prompt_per_second"):
                    value = row[prefix + metric]
                    require(math.isfinite(value) and value > 0, f"Missing timing at row {i}")
    return f"GPU: {len(profiles)} distinct configurations passed on one GPU, 4 timed requests per configuration."


def read_gateway_log(path):
    events = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
              if line.strip().startswith("{")]
    parents = [r for r in events if r.get("phase") == "executive"]
    inventories = [r for r in events if r.get("phase") == "session_evidence"]
    require(len(parents) == len(inventories) == 1, "Expected one executive and one session inventory")
    parent, inventory = parents[0], inventories[0]
    envelope = json.loads(parent["stdout"])
    meta = envelope["result"]["meta"]
    agent = meta["agentMeta"]
    return {
        "executive": {
            "key": parent["key"], "exit": parent["exit"], "status": envelope["status"],
            "runId": envelope["runId"], "sessionId": agent["sessionId"],
            "terminalReceipt": agent["terminalReceipt"], "trace": meta["executionTrace"],
            "final": envelope["result"]["payloads"][0]["text"],
        },
        "inventoryExit": inventory["exit"], "sessions": inventory["matching"],
        "restores": [e.get("exit") for e in events if e.get("phase") == "restore"],
        "configured": [e.get("path") for e in events if e.get("phase") == "configure"],
        "restored": [e.get("path") for e in events if e.get("phase") == "restore"],
    }


def check_delegation(run):
    parent = run["executive"]
    receipt, trace = parent["terminalReceipt"], parent["trace"]
    route = ("betelgeuse", "local-agent")
    require(parent["exit"] == run["inventoryExit"] == 0 and parent["status"] == "ok",
            "Gateway turn or session inventory failed")
    for entry in (receipt["requested"], receipt["effective"]):
        require((entry["provider"], entry["model"]) == route, "Executive selected another route")
    require(receipt["rerouted"] is False and trace["fallbackUsed"] is False
            and (trace["winnerProvider"], trace["winnerModel"]) == route, "Executive fallback detected")
    require("sessions_spawn" in receipt["successfulToolNames"], "No successful spawn receipt")
    require(receipt["sessionId"] == parent["sessionId"] and receipt["runId"] == parent["runId"],
            "Executive receipt belongs to a different run")
    sessions = run["sessions"]
    require(len(sessions) == 3 and len({s["key"] for s in sessions}) == 3
            and len({s["sessionId"] for s in sessions}) == 3
            and len({s["lastRunId"] for s in sessions}) == 3, "Expected three distinct sessions")
    by_role = {row["agentId"]: row for row in sessions}
    require(set(by_role) == {"executive", "knowledge", "reflection"}, "Unexpected agent roles")
    root = by_role["executive"]
    require(root["key"] == parent["key"] and root["lastRunId"] == parent["runId"]
            and root["sessionId"] == parent["sessionId"], "Parent inventory did not match the terminal run")
    require(all(row["status"] == "done" and not row.get("abortedLastRun") for row in sessions),
            "One or more sessions did not complete")
    children = [by_role["knowledge"], by_role["reflection"]]
    require(len(root["childSessions"]) == 2 and set(root["childSessions"]) == {c["key"] for c in children},
            "Unexpected child session set")
    for child in children:
        require(child["parentSessionKey"] == child["spawnedBy"] == parent["key"], "Wrong child parent")
        require((child["modelProvider"], child["model"]) == route, "Child did not use the local route")
    require(json.loads(parent["final"]) == {"ALPHA": 55, "BETA": 85}, "Incorrect executive synthesis")
    require(all(code == 0 for code in run["restores"]), "A gateway setting failed to restore")
    if "configured" not in run:
        require(len(run["restores"]) == 9, "Missing historical restoration receipts")
    if "configured" in run:
        require(run["configured"] == run["restored"][::-1], "Missing configuration restoration receipt")
    return "Delegation: one Betelgeuse executive and two completed local workers. ALPHA=55, BETA=85."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, help="Check a new GPU results.json")
    parser.add_argument("--gateway-log", type=Path, help="Check a new gateway JSONL log")
    args = parser.parse_args()
    try:
        if not (args.gpu or args.gateway_log):
            check_archive()
            print("Archive checksums match.")
            args.gpu = EVIDENCE / "gpu" / "results.json"
            print(check_delegation(load(EVIDENCE / "delegation" / "receipt.json")))
        if args.gpu:
            print(check_gpu(load(args.gpu)))
        if args.gateway_log:
            print(check_delegation(read_gateway_log(args.gateway_log)))
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
