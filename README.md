# Local Inference Evaluation Suite

This repository brings together three existing benchmarks for local model serving, function calling, and OpenClaw delegation. You can check the saved results with Python alone. Live runs have separate commands so the GPU server and gateway can run on different machines.

| Benchmark | Recorded result | Evidence |
| --- | --- | --- |
| GPU tuning | 20 distinct configurations on one NVIDIA RTX 3060 12 GiB. All 20 completed the timing and lookup checks. | [Configuration rows](evidence/gpu/results.json) · [Server excerpts](evidence/gpu/server-starts.json) |
| Native tool calling | 120/120 strict native tests passed across 24 prompts and five repetitions. The model requested a function 80 times and correctly answered directly 40 times. Compact JSON passed 110/120 under strict scoring. | [All 240 responses](evidence/tool_contract/results.jsonl) · [Cases](evidence/tool_contract/cases.json) · [Summary](evidence/tool_contract/summary.md) |
| All-local delegation | One executive spawned two independent workers, both completed on the local Betelgeuse route, and the executive returned both correct values. | [Gateway receipt and session records](evidence/delegation/receipt.json) |

The tool suite uses synthetic functions. Its 120 native decisions include 40 cases where calling a function would have been a mistake. The GPU sweep's separate lookup probes are excluded from that count.

## Verify the saved results first

From the repository root in PowerShell, run the following with Python 3.10 or newer. This requires no model files, GPU, credentials, network connection, or third-party Python packages.

```powershell
python -B verify.py
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s suites/tool_contract -p "test_*.py" -v
```

The verifier checks the [file hashes](evidence/SHA256SUMS), counts unique GPU profiles, checks token lengths and timings, and replays the strict scorer against recorded model outputs. For delegation it checks the executive's effective route, fallback flag, successful spawn, two distinct completed child sessions, their parent links and provider/model fields, and the final numeric answer. A failed check returns a nonzero exit code. The integration test starts a temporary loopback mock for 16 synthetic requests.

## Reproduce the runs

The archived workstation used Windows, an RTX 3060 with 12 GiB VRAM, approximately 32 GiB RAM, and Betelgeuse v0.10.0 with its CUDA 13 build. The engine, GGUF weights, and OpenClaw gateway are external prerequisites. Set the paths below for your machine. Fresh runs go under the ignored `results/` directory. Use a fresh destination for each trial.

### 1. GPU sweep

The [GPU runner](suites/gpu/betelgeuse_sweep.py) starts a fresh local server for each setting on port 18080 and stops its own server after each trial. It requires NVIDIA's `nvidia-smi` on PATH and the Python package `psutil`. The original GGUF was Qwen3-4B-Instruct-2507-Q5_K_M.

```powershell
python -m pip install -r requirements.txt
$engine = "$env:USERPROFILE\Desktop\Betelgeuse\portable-cuda13\bin\bel-server.exe"
$small = 'G:\lmstudio-models\Qwen3-4B-Instruct-2507-Q5_K_M.gguf'
python suites/gpu/betelgeuse_sweep.py --engine $engine --model $small --smoke --output results/gpu-smoke
python suites/gpu/betelgeuse_sweep.py --engine $engine --model $small --output results/gpu-full
python verify.py --gpu results/gpu-full/results.json
```

The full sweep starts with 8K, 16K, 32K, and 64K context limits crossed with FP16, Q8_0, and Q4_0 KV caches. It selects a fast 32K setting by adding four request times, then explores microbatch sizes, Flash Attention, CUDA graphs, layer offload, and alternative KV formats. Deduplication and measured winners determine the final count. The saved run contains 20 unique settings, and the verifier checks that baseline.

Each setting uses two prompts, each run cold and warm, with 128 generated tokens per request. The longer prompt was about 7,813 tokens. The context column measures capacity allocated to the server. A 64K setting run with a 7,813-token prompt establishes performance at that prompt length. The runner samples RAM, VRAM and temperature and records a synthetic city-lookup decision. Resource guards stop a cell at 95% RAM, 98% VRAM, or 85 °C. The results include JSON, CSV, a timing ranking and per-server logs.

### 2. Native and compact tool contracts

Start the larger model after the GPU sweep has released the GPU. The historical run used Qwen3-30B-A3B-Instruct-2507-Q4_K_M with a 32K context and CPU-resident experts. The following is the reference Windows launch. Leave this terminal running for the tool suite.

```powershell
$engine = "$env:USERPROFILE\Desktop\Betelgeuse\portable-cuda13\bin\bel-server.exe"
$large = 'G:\lmstudio-models\unsloth\qwen3-30b-a3b-instruct-2507-gguf\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf'
& $engine -m $large -a local-agent --host 127.0.0.1 --port 18763 -c 32768 -np 1 `
  -ngl all -cmoe --moe-cache-mib 6144 -ctk f16 -ctv f16 -b 2048 -ub 1024 `
  -fa on -fit off --jinja --reasoning off
```

From the repository root in a second PowerShell terminal, run the [original contract runner](suites/tool_contract/benchmark.py). The 19-tool catalog and five repetitions are explicit because the preset alone uses different defaults.

```powershell
python suites/tool_contract/benchmark.py --preset standard --catalog-sizes 19 --repetitions 5 `
  --url http://127.0.0.1:18763/v1/chat/completions --model local-agent `
  --temperature 0 --max-tokens 192 --seed 2026 --output results/tools-standard
python verify.py --tools results/tools-standard/results.jsonl
```

The baseline sends 240 requests, with one native and one compact request for each prompt and repetition. The [fixtures](suites/tool_contract/fixtures.py) define the expected function, argument checks and correct abstentions. The runner scores generated requests without executing the functions. The [protocol](suites/tool_contract/PROTOCOL.md) explains compact scoring. A new run can produce different outcomes. The verifier checks whether it meets the historical native target and reports the compact score separately.

Use `--preset smoke` for a short API check. For authenticated inference, supply the token through the process environment variable `STRATA_API_KEY` or choose a different variable name with `--api-key-env`. Use an endpoint URL free of embedded credentials because the runner records the URL in its output. Stop the foreground model server with Ctrl+C when finished.

### 3. All-local OpenClaw delegation

Run [the gateway script](suites/delegation/openclaw_real_gateway_benchmark.cjs) **inside a dedicated OpenClaw test environment** with Node.js 20+, the OpenClaw CLI on PATH, and the gateway's JSON configuration available at `OPENCLAW_CONFIG_PATH` or `~/.openclaw/openclaw.json`. The historical run used a NAS gateway and a local Windows inference host. For a single host, the loopback example below works when both processes share a network namespace. For a NAS, use the private inference URL reachable from that gateway.

Prepare the `betelgeuse/local-agent` route to the locally served 30B model. Configure the `executive` agent to spawn `knowledge` and `reflection` with that same route. Expose native spawning and waiting tools directly, and disable hosted fallbacks in the test deployment. The runner checks the endpoint against the provider config. The gateway's CLI schema must support the flags and receipt fields used by the included runner.

```sh
mkdir -p results
node suites/delegation/openclaw_real_gateway_benchmark.cjs --run --base-url http://127.0.0.1:18763/v1 > results/gateway.jsonl
python verify.py --gateway-log results/gateway.jsonl
```

The default live command uses a preconfigured provider and creates benchmark sessions. On a disposable gateway with no existing Betelgeuse provider, you can add `--configure` to temporarily register the provider, adjust model permissions, and change gateway-wide tool presentation. This mode requires `BETELGEUSE_API_KEY` in the gateway and CLI environments, existing per-agent allowlists, and the tested conditional config commands. It attempts to restore settings in reverse order in a finally block. Check the restore records after a failure or interruption. Keep raw gateway logs private.

The historical challenge delegates 63 − 8 to Knowledge and 31 × 3 − 8 to Reflection. The executive returned `{"ALPHA":55,"BETA":85}`. The executive inventory row carries a hosted default. Its matching run-specific terminal receipt and execution trace identify Betelgeuse as the effective model with no fallback. Both child records show the local route and completed status. Child history retrieval failed, so the archived evidence establishes the session linkage, route and final answer without individual worker transcripts. The single synthetic trial measures functional delegation. Overlapping child sessions shared one inference slot.

## Evidence and Git hygiene

The [provenance record](evidence/provenance.json) identifies the original source hashes and the transformations used for this copy. SHA-256 detects changes to the saved files since packaging. The original runs remain in their source folders. Review [the evidence notes](evidence/README.md) for scope and limitations.

This repository excludes local environment files, credentials, generated run directories, model weights and raw gateway logs. The local pre-commit hook scans staged Git objects. Enable it again after cloning and check the full history with these commands.

```powershell
git config --local core.hooksPath .githooks
python -B check_secrets.py --history
```

Keep secrets in the process environment or gateway secret store. The scanner checks common credential patterns and sensitive paths. Review new evidence before staging it, especially generated responses, gateway transcripts, and server commands.
