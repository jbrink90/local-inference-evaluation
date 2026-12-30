# Local inference evaluation

| Project | What it tests | Saved result |
| --- | --- | --- |
| [Model benchmarks](model-benchmarks/) | How fast does a model respond, does it request the right tool, and can OpenClaw delegate locally? | 20 GPU configurations passed the lookup check. Two local workers completed one delegation trial. |
| [Compact-v1](compact-v1/) | How much can shorter tool descriptions save and how does accuracy change? | 68.2% fewer input tokens. Strict accuracy went from 100% to 91.7% in the Python comparison. |

Each folder has its own runners, tests, saved records and verifier. Run `python -B verify.py` inside either project. The 120 native requests belong to the paired compaction experiment as its control group. The GPU sweep uses its own city lookup. The RustingStrata server tests live in compact-v1.

## Repository checks

Run `python -B -m unittest discover -s tests` from the root for Git hygiene tests.

This repository excludes local environment files, credentials, generated run directories, model weights and raw gateway logs. The local pre-commit hook scans staged Git objects. Enable it again after cloning and check the full history with these commands.

```powershell
git config --local core.hooksPath .githooks
python -B check_secrets.py --history
```

Keep secrets in the process environment or gateway secret store. The scanner checks common credential patterns and sensitive paths. Review new evidence before staging it, especially generated responses, gateway transcripts, and server commands.

My original benchmark data and documentation are available under
[CC BY 4.0](./LICENSE-DATA.md).
