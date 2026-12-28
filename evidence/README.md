# Evidence guide

These are archived measurements from the December 2026 Betelgeuse evaluation. Packaging and offline verification did not repeat the GPU workload or run a new gateway turn. All three benchmarks ran against local inference. They used different models and workloads.

## How to inspect the records

1. [GPU results](gpu/results.json) contain one row per combination of context, KV cache, microbatch, Flash Attention, graphs, and offloaded layers. The zero-based position of a row identifies its [server log](gpu/server-starts.json). For example, row 12 corresponds to server-12.log. The 32K FP16 profile at microbatch 1,024 recorded 2,953.7 long cold prompt tokens/s and 67.6 generated tokens/s, with 8,537 MiB sampled VRAM. This was a single adaptive sweep on one RTX 3060. The graphs field records the requested environment setting.
2. [Tool responses](tool_contract/results.jsonl) include both arms in their original order. Filter on variant=native for the 120 native requests. Of 24 cases, 16 require a mock function and eight require abstaining. Five repetitions yield 80 structured function requests and 40 direct answers. The strict native score checks the expected action, schema, and case-specific constraints. An abstention requires a nonempty response without a tool request. The scorer does not establish the factual quality of free-text answers. A second [compact-format arm](tool_contract/summary.md) measures a different output protocol.
3. [Delegation](delegation/receipt.json) contains the executive terminal receipt, winning route, final JSON, and three session inventory rows. The effective executive route is authoritative for that run. The hosted model in the executive inventory row is the saved default. The child rows show Betelgeuse as the provider, local-agent as the model, the same parent key in both linkage fields, and completed status. The child history calls returned exit code 1. No child transcripts were available. The overlapping child session times establish orchestration on a single-slot server. The evidence covers model routing and does not include a network-isolation audit.

## Sources

The original [source hashes](provenance.json) identify the inputs used to create this snapshot. The original comparison report, Betelgeuse-vs-RustingStrata-2026-12-21.md, supplied the hardware, engine version and mapping of local-agent to the Qwen3 30B GGUF. The report and gateway runner came from the December 21 Codex project. The saved outputs came from these directories in local-llm-backend-benchmarks/results:

- GPU sweep: betelgeuse-sweep-1797903033522323000
- Contract: betelgeuse-30b-32k-contract
- Gateway: betelgeuse-30b-32k-openclaw/betelgeuse-real-gateway-benchmark.log

The reference is the completed 20-row sweep, the expanded 19-tool catalog, and the real gateway trial. Earlier smoke runs, an unsuccessful isolated agent run, and separate trials with hosted workers are outside these counts.

The GPU runner now accepts local engine and weight paths. The tool runner and fixtures are the originals from the backend suite. The gateway runner now takes an endpoint argument and requires explicit opt-in for temporary settings. The shared scorer checks the archived results and new live receipts. The archived CLI history and the local originals can be compared using the source digests. The saved hashes are consistency checks and rely on the original measurements for provenance.
