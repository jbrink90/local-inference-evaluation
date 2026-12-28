"""Check Git objects without printing matched values. Standard library only."""
import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PATTERNS = {
    "private key": r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----",
    "provider token": r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[\w-]{32,}|(?:AKIA|ASIA)[A-Z0-9]{16}|xox[baprs]-[\w-]{10,})",
    "authorization value": r"(?i)\b(?:Bearer|Basic)\s+[a-z0-9._~+/=-]{12,}",
    "credentials in URL": r"(?i)https?://[^/\s:@]+:[^/\s@]+@",
    "credential query": r"(?i)[?&](?:access_token|api[_-]?key|token|signature|password)=[^&\s\"']+",
    "literal credential": (
        r"""(?ix)["']?\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"""
        r"""client[_-]?secret|password|passwd|secret[_-]?key|token|[a-z0-9_]+_(?:api_key|secret|token|password))["']?\s*[:=]\s*"""
        r"""(?:["'](?!\$\{[A-Z_][A-Z0-9_]*\}["'])[^"'\r\n]+["']|[a-z0-9_-]{12,}(?=\s*(?:$|[,;])))"""
    ),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def blocked_path(name):
    path = PurePosixPath(name.lower().replace("\\", "/"))
    return any(part.startswith(".env") or part.endswith(".env") or ".env." in part
               or part in {"results", "scratch", "node_modules", ".venv", ".ssh", ".aws"}
               for part in path.parts) or (
        path.name.endswith((".p12", ".pem", ".pfx", ".key", ".log", ".gguf", ".secret",
                            ".credentials", ".token", ".local.json", ".local.yaml", ".local.yml", ".local.toml"))
        or path.name in {"openclaw.json", "auth-profiles.json", "id_rsa", "id_ed25519"}
        or re.search(r"(?:credentials|secrets|api-keys?|admin-key)\.(?:json|txt|ya?ml)$", path.name)
    )


def inspect(label, data):
    if b"\0" in data:
        raise ValueError(f"Unexpected binary data in {label}")
    body = data.decode("utf-8-sig")
    for kind, pattern in PATTERNS.items():
        match = re.search(pattern, body)
        if match:
            line = body.count("\n", 0, match.start()) + 1
            raise ValueError(f"Potential {kind} at {label} line {line}. Review locally.")


def scan(history):
    revisions = git("rev-list", "--all").decode().splitlines() if history else [None]
    scanned = set()
    for rev in revisions:
        if rev:
            inspect("commit " + rev[:12], git("show", "-s", "--format=%B", rev))
            entries = git("ls-tree", "-rz", rev)
        else:
            entries = git("ls-files", "--stage", "-z")
        for record in entries.split(b"\0"):
            if not record:
                continue
            info, raw_path = record.split(b"\t", 1)
            name = raw_path.decode("utf-8")
            mode, kind, object_id = info.decode().split()
            oid = object_id if history else kind
            if blocked_path(name) or mode not in ("100644", "100755"):
                raise ValueError(f"Excluded path or unsupported file type: {name}")
            if oid not in scanned:
                if int(git("cat-file", "-s", oid)) > 5 * 1024 * 1024:
                    raise ValueError(f"Review oversized file before committing: {name}")
                inspect(name, git("cat-file", "blob", oid))
                scanned.add(oid)
    print(f"Checked {len(scanned)} unique files across {len(revisions)} "
          + ("commits." if history else "staged snapshot."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", action="store_true")
    mode.add_argument("--staged", action="store_true")
    try:
        scan(parser.parse_args().history)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        sys.exit(f"Secret check failed: {exc}")
