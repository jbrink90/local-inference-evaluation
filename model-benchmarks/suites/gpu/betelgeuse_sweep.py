"""Sweep Betelgeuse CUDA settings against a local GGUF, one server at a time."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

import socket


PORT = 18080
URL = f'http://127.0.0.1:{PORT}'
rows = []
seen = set()


def request(path, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(URL + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def resources():
    import psutil

    ram = psutil.virtual_memory().percent
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,temperature.gpu', '--format=csv,noheader,nounits'], text=True, timeout=25)
    used, total, temp = map(float, raw.splitlines()[0].split(','))
    if ram >= 95 or used / total >= .98 or temp >= 85:
        raise RuntimeError(f'Resource guard: RAM {ram}%, VRAM {used}/{total} MiB, GPU {temp} C')
    return ram, used, temp


def save():
    (RESULTS / 'results.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    fields = sorted({key for row in rows for key in row})
    with (RESULTS / 'results.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def run(ctx, kv, batch=512, flash='on', graphs=True, layers='all'):
    config = (ctx, kv, batch, flash, graphs, layers)
    if config in seen:
        return
    seen.add(config)
    row = dict(context=ctx, kv=kv, batch=batch, flash=flash, graphs=graphs, gpu_layers=layers)
    print('START', row, flush=True)
    env = os.environ.copy()
    env.pop('GGML_CUDA_DISABLE_GRAPHS', None)
    if not graphs:
        env['GGML_CUDA_DISABLE_GRAPHS'] = '1'
    args = [
        str(ENGINE), '-m', str(MODEL), '-a', 'sweep', '--host', '127.0.0.1',
        '--port', str(PORT), '-c', str(ctx), '-np', '1', '-ngl', str(layers),
        '-ctk', kv, '-ctv', kv, '-b', str(max(2048, batch)), '-ub', str(batch),
        '-fa', flash, '-fit', 'off', '--jinja',
    ]
    row['command'] = subprocess.list2cmdline(args)
    process = None
    try:
        resources()
        with (RESULTS / f'server-{len(rows):02}.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(args, cwd=ENGINE.parent, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            deadline = time.monotonic() + 100
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'Server exited with {process.returncode}')
                try:
                    if request('/health', timeout=2).get('status') == 'ok':
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError('Server did not become ready')
            row['startup_ram'], row['startup_vram_mib'], row['startup_temp_c'] = resources()
            # Fixed workloads: force exactly 128 generated tokens for comparable timings.
            for size, repeat_count in [('short', 100), ('long', 600)]:
                prompt = 'Read the following technical notes.\n' + ('A local inference server processes language model tokens and manages memory efficiently.\n' * repeat_count) + '\nContinue explaining model deployment in detail:'
                for cache in ('cold', 'warm'):
                    started = time.perf_counter()
                    response = request('/completion', {'prompt': prompt, 'n_predict': 128, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': cache == 'warm', 'stream': False})
                    timing = response['timings']
                    prefix = f'{size}_{cache}_'
                    for field in ('prompt_n', 'prompt_ms', 'prompt_per_second', 'predicted_n', 'predicted_ms', 'predicted_per_second'):
                        row[prefix + field] = timing.get(field)
                    row[prefix + 'wall_ms'] = (time.perf_counter() - started) * 1000
                    ram, vram, temp = resources()
                    row['max_ram_percent'] = max(row.get('max_ram_percent', 0), ram)
                    row['max_vram_mib'] = max(row.get('max_vram_mib', 0), vram)
                    row['max_gpu_temp_c'] = max(row.get('max_gpu_temp_c', 0), temp)
                    if timing.get('predicted_n') != 128:
                        raise RuntimeError('Unexpected generation length')
            tool = {'type': 'function', 'function': {'name': 'lookup', 'description': 'Look up a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}
            msg = request('/v1/chat/completions', {'model': 'sweep', 'messages': [{'role': 'user', 'content': 'Call lookup for Indianapolis.'}], 'tools': [tool], 'tool_choice': 'required', 'temperature': 0, 'max_tokens': 128})['choices'][0]['message']
            call = msg['tool_calls'][0]['function']
            row['tool_pass'] = call['name'] == 'lookup' and json.loads(call['arguments']) == {'city': 'Indianapolis'}
            row['status'] = 'passed' if row['tool_pass'] else 'failed_tool'
    except Exception as error:
        row['status'] = 'failed'
        row['error'] = str(error)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        rows.append(row)
        save()
        print('DONE', row['status'], row.get('long_cold_prompt_per_second'), row.get('long_cold_predicted_per_second'), row.get('error', ''), flush=True)


def rank(row):
    return row['short_cold_wall_ms'] + row['long_cold_wall_ms'] + row['short_warm_wall_ms'] + row['long_warm_wall_ms']


def sweep(smoke):
    print('Results:', RESULTS, flush=True)
    if smoke:
        run(8192, 'f16')
        return
    # Full context/cache matrix first, with safe default batch and full GPU offload.
    for ctx, kv in itertools.product((8192, 16384, 32768, 65536), ('f16', 'q8_0', 'q4_0')):
        run(ctx, kv)
    # Explore batch sizes around the best 32K cache configuration.
    eligible = [r for r in rows if r['status'] == 'passed' and r['context'] == 32768]
    if not eligible:
        eligible = [r for r in rows if r['status'] == 'passed']
    if not eligible:
        return
    best = min(eligible, key=rank)
    ctx, kv = best['context'], best['kv']
    for batch in (1024, 2048, 4096):
        run(ctx, kv, batch)
    best = min((r for r in rows if r['status'] == 'passed' and r['context'] == ctx), key=rank)
    batch = best['batch']
    # Quantized V cache needs FlashAttention. Evaluate flash-off using FP16.
    run(ctx, 'f16', batch, flash='off')
    run(ctx, kv, batch, graphs=False)
    run(ctx, kv, batch, layers='20')
    # Test interactions of the winning batch with the other viable KV choices.
    for other in ('f16', 'q8_0', 'q4_0'):
        run(ctx, other, batch)
    winners = sorted((r for r in rows if r['status'] == 'passed' and r['context'] == ctx), key=rank)
    (RESULTS / 'ranking.json').write_text(json.dumps(winners, indent=2), encoding='utf-8')
    print('BEST', winners[0] if winners else 'none', flush=True)


def main():
    global ENGINE, MODEL, RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True, help='Path to bel-server.exe')
    parser.add_argument('--model', type=Path, required=True, help='Path to the 4B GGUF')
    parser.add_argument('--output', type=Path, default=Path('results') / f'gpu-{time.time_ns()}')
    parser.add_argument('--smoke', action='store_true', help='Run one 8K FP16 configuration')
    args = parser.parse_args()
    ENGINE, MODEL, RESULTS = args.engine.resolve(), args.model.resolve(), args.output.resolve()
    if not ENGINE.is_file() or not MODEL.is_file():
        parser.error('Provide existing engine and GGUF files')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', PORT))
    resources()
    RESULTS.mkdir(parents=True, exist_ok=False)
    sweep(args.smoke)
    return 0 if rows and all(r['status'] == 'passed' for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
