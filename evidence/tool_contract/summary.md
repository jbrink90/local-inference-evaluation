# Tool-Contract Benchmark Results

Completed requests: **240**; paired A/B tasks: **120**.
Median paired prompt-token saving: **68.25%** (where token counts are available).

| Catalog | Variant | Runs | Strict success | Relaxed success | Selection correct | Protocol valid | HTTP errors | Avg prompt tokens | Median wall time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19 | native | 120 | 100.0% | — | 100.0% | 100.0% | 0 | 1602.62 | 1133.78 ms |
| 19 | compact | 120 | 91.7% | 100.0% | 100.0% | 91.7% | 0 | 509.62 | 972.38 ms |

## Failures

- `unload_direct` [compact, 19 tools, rep 5]: expected tool model_unload; received invalid
- `unload_short` [compact, 19 tools, rep 1]: expected tool model_unload; received invalid
- `unload_direct` [compact, 19 tools, rep 1]: expected tool model_unload; received invalid
- `unload_short` [compact, 19 tools, rep 3]: expected tool model_unload; received invalid
- `unload_direct` [compact, 19 tools, rep 3]: expected tool model_unload; received invalid
- `unload_direct` [compact, 19 tools, rep 2]: expected tool model_unload; received invalid
- `unload_short` [compact, 19 tools, rep 2]: expected tool model_unload; received invalid
- `unload_short` [compact, 19 tools, rep 4]: expected tool model_unload; received invalid
- `unload_short` [compact, 19 tools, rep 5]: expected tool model_unload; received invalid
- `unload_direct` [compact, 19 tools, rep 4]: expected tool model_unload; received invalid

## Interpretation

Strict scores remain comparable to v1. Relaxed compact scores are *additional diagnostics*, not a replacement for the baseline.
Relaxed parser accepts plain-text answers and omitted empty input on registered zero-argument tools only.
Raw model text is capped at 4000 characters per call; it can contain snippets of test prompts and paths.
One model run per arm is **not statistically reliable**. Compare repeated, paired runs.
Server cold loads, caching, and competing GPU tasks can confound wall-clock time.
Tool execution is simulated; success measures selection and argument generation, not actual network/file operations.
Native and compact arms also have different output protocols; neither proves format alone caused changes.
