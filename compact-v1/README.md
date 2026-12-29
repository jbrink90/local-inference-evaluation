# Prompt compaction and compact-v1

How much prompt space can a compact tool directory save, and how often can the client use the response without repair?

Qwen3-30B-A3B-Instruct-2507 received the same 24 prompts five times per format, with 19 tools available. The native baseline sent full schemas and expected native tool calls. The compact version put a short directory in the system prompt and required JSON output. The runner scored synthetic requests without executing them.

| Format | Total prompt tokens | Mean per request | Strict passes |
| --- | ---: | ---: | ---: |
| Native | 192,315 | 1,602.62 | 120/120 (100%) |
| Compact | 61,155 | 509.62 | 110/120 (91.7%) |

**Compact saved 131,160 prompt tokens (68.2% overall), about 1,093 per request. Strict accuracy fell by 8.3 percentage points.** The median saving across individual pairs was 68.25%.

Both formats selected the correct action in all 120 trials, including 80 function requests and 40 correct abstentions. All ten strict failures involved compact `model_unload` responses. The relaxed parser accepted all ten. Because the response format changed alongside the prompt, this comparison cannot isolate the effect of shortening the prompt alone.

### RustingStrata integration

The [Python runner](suites/tool_contract/benchmark.py) builds the compact prompt and parses replies on the client. The saved comparison ran against Betelgeuse. It requires no RustingStrata patch. Implementing the same idea **inside RustingStrata** did require server changes. The RustingStrataFork repository added opt-in `compact-v1` validation and normalization in `4fce50c`, then bounded repair in `e011308`. The scores above measure the original model responses before server-side repair.

[Run the comparison](#reproduce-the-client-comparison) · [All 240 responses](evidence/tool_contract/results.jsonl) · [Cases](evidence/tool_contract/cases.json) · [Scoring summary](evidence/tool_contract/summary.md)

## Offline verification

Run from this folder with Python 3.10 or newer. Offline checks use the standard library.

```powershell
python -B verify.py
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s suites/tool_contract -p "test_*.py" -v
```

## Reproduce the runs

The archived workstation used Windows, an RTX 3060 with 12 GiB VRAM, approximately 32 GiB RAM, and Betelgeuse v0.10.0 with its CUDA 13 build. The engine and GGUF weights are external prerequisites. Set the paths below for your machine. Fresh runs go under the ignored `results/` directory. Use a fresh destination for each trial.

### Reproduce the client comparison

The historical run used Qwen3-30B-A3B-Instruct-2507-Q4_K_M with a 32K context and CPU-resident experts. The following is the reference Windows launch. Leave this terminal running for the test.

```powershell
$engine = "$env:USERPROFILE\Desktop\Betelgeuse\portable-cuda13\bin\bel-server.exe"
$large = 'G:\lmstudio-models\unsloth\qwen3-30b-a3b-instruct-2507-gguf\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf'
& $engine -m $large -a local-agent --host 127.0.0.1 --port 18763 -c 32768 -np 1 `
  -ngl all -cmoe --moe-cache-mib 6144 -ctk f16 -ctv f16 -b 2048 -ub 1024 `
  -fa on -fit off --jinja --reasoning off
```

From this project folder in a second PowerShell terminal, run the [contract runner](suites/tool_contract/benchmark.py). The 19-tool catalog and five repetitions are explicit because the preset alone uses different defaults.

```powershell
python suites/tool_contract/benchmark.py --preset standard --catalog-sizes 19 --repetitions 5 `
  --url http://127.0.0.1:18763/v1/chat/completions --model local-agent `
  --temperature 0 --max-tokens 192 --seed 2026 --output results/tools-standard
python verify.py --tools results/tools-standard/results.jsonl
```

The baseline sends 240 requests, with one native and one compact request for each prompt and repetition. The [fixtures](suites/tool_contract/fixtures.py) define the expected function, argument checks and correct abstentions. The runner scores generated requests without executing the functions. The [protocol](suites/tool_contract/PROTOCOL.md) explains compact scoring. A new run can produce different outcomes. The verifier checks whether it meets the historical native target and reports the compact score separately.

Use `--preset smoke` for a short API check. For authenticated inference, supply the token through the process environment variable `STRATA_API_KEY` or choose a different variable name with `--api-key-env`. Use an endpoint URL free of embedded credentials because the runner records the URL in its output. Stop the foreground model server with Ctrl+C when finished.

### Test server-side compact-v1

Use a RustingStrata build with compact-v1 enabled and a loaded model. Adjust the URL and model alias. This sends full tool definitions with the compact-v1 switch. Add strata-compact-repair to the variants only on a build supporting repair.

~~~powershell
python suites/tool_contract/benchmark.py --preset smoke --variants native strata-compact --catalog-sizes 19 --repetitions 1 --url http://127.0.0.1:8080/v1/chat/completions --model local-agent --output results/server-smoke
~~~

The [server tests](suites/tool_contract/test_server_compact.py) check request construction and reply handling offline. The archived 68.2% saving applies only to the client comparison. See [evidence notes](evidence/README.md) for source versions.
