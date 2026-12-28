const fs = require('node:fs');
const {spawnSync} = require('node:child_process');
const {randomUUID} = require('node:crypto');
const {isDeepStrictEqual} = require('node:util');

// Run directly in the benchmark gateway's CLI environment.
const configFile = process.env.OPENCLAW_CONFIG_PATH || require('node:path').join(
    require('node:os').homedir(), '.openclaw', 'openclaw.json');
const args = process.argv.slice(2);
const usage = 'node openclaw_real_gateway_benchmark.cjs --run [--configure] --base-url http://127.0.0.1:18763/v1';
if (!args.length || args.includes('--help')) {
    console.log(usage);
    process.exit(0);
}
if (!args.includes('--run') || !args.includes('--base-url') || args.indexOf('--base-url') === args.length - 1) {
    throw new Error(usage);
}
const endpoint = new URL(args[args.indexOf('--base-url') + 1]);
const localHost = require('node:net').isIPv4(endpoint.hostname) && /^(127\.|10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)/.test(endpoint.hostname);
if (!(localHost || ['localhost', '[::1]'].includes(endpoint.hostname)) ||
    !['http:', 'https:'].includes(endpoint.protocol) || endpoint.username || endpoint.password ||
    endpoint.search || endpoint.hash || endpoint.pathname.replace(/\/$/, '') !== '/v1') {
    throw new Error('Supply a loopback or private IP endpoint ending in /v1');
}
const baseUrl = endpoint.href.replace(/\/$/, '');
const model = 'betelgeuse/local-agent';
const tag = 'belbench-' + randomUUID().slice(0, 8);
const changes = [];
const native = ['sessions_spawn', 'sessions_yield', 'subagents', 'sessions_history', 'agents_wait'];

function read(path) {
    return path.split('.').reduce((value, part) => value?.[part], JSON.parse(fs.readFileSync(configFile, 'utf8')));
}

function cli(args, timeout = 60000) {
    const r = spawnSync('openclaw', args, {encoding: 'utf8', timeout, maxBuffer: 8 * 1024 * 1024});
    return {exit: r.status, stdout: r.stdout || '', stderr: r.stderr || '', error: r.error?.message};
}

function set(path, value) {
    const before = read(path);
    const guard = before === undefined ? ['--expect-current-absent'] : ['--expect-current-json', JSON.stringify(before)];
    const r = cli(['config', 'set', path, JSON.stringify(value), '--strict-json', '--replace', ...guard]);
    console.log(JSON.stringify({phase: 'configure', path, exit: r.exit, error: r.exit === 0 ? undefined : r.stderr || r.stdout || r.error}));
    if (r.exit !== 0) throw new Error(`Configuration update failed for ${path}`);
    changes.push({path, before, value: read(path)});
}

function restore() {
    for (const {path, before, value} of changes.reverse()) {
        if (!isDeepStrictEqual(read(path), value)) {
            process.exitCode = 1;
            console.log(JSON.stringify({phase: 'restore', path, error: 'Value changed independently; skipped'}));
            continue;
        }
        const args = before === undefined ? ['config', 'unset', path] : ['config', 'set', path, JSON.stringify(before), '--strict-json', '--replace', '--expect-current-json', JSON.stringify(value)];
        const r = cli(args);
        if (r.exit !== 0) process.exitCode = 1;
        console.log(JSON.stringify({phase: 'restore', path, exit: r.exit, error: r.exit === 0 ? undefined : r.stderr || r.stdout || r.error}));
    }
}

function configure() {
    if (read('models.providers.betelgeuse') !== undefined) throw new Error('Betelgeuse provider already exists; refusing to overwrite it');
    if (!process.env.BETELGEUSE_API_KEY) {
        throw new Error('Set BETELGEUSE_API_KEY in the isolated gateway and CLI environment before --configure.');
    }
    set('models.providers.betelgeuse', {
        baseUrl, apiKey: '${BETELGEUSE_API_KEY}', api: 'openai-completions',
        models: [{id: 'local-agent', name: 'Qwen3 30B Betelgeuse', reasoning: false, input: ['text'], contextWindow: 32768, maxTokens: 2048, cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}, compat: {supportsUsageInStreaming: true}}]
    });
    set('agents.defaults.models', {...read('agents.defaults.models'), [model]: {alias: 'betelgeuse-bench'}});
    for (const id of ['executive', 'knowledge', 'reflection']) {
        const path = `agents.entries.${id}.modelPolicy.allow`;
        set(path, [...new Set([...read(path), model])]);
        const tools = id === 'executive' ? native : ['read'];
        set(`agents.entries.${id}.tools.byProvider.betelgeuse`, {allow: tools});
    }
    // Advertise the real delegation tools directly, as in the earlier RustingStrata benchmark.
    set('tools.toolSearch', {mode: 'tools', exclude: native.map(name => ({source: 'openclaw', name}))});
}

function run() {
    if (args.includes('--configure')) configure();
    const provider = read('models.providers.betelgeuse');
    if (provider?.baseUrl?.replace(/\/$/, '') !== baseUrl ||
        !provider.models?.some(entry => entry.id === 'local-agent')) {
        throw new Error('Expected a matching betelgeuse/local-agent route. Check the benchmark gateway config.');
    }
    const prompt = `Synthetic read-only delegation benchmark ${tag}. Spawn exactly two independent child sessions before answering. Use sessions_spawn directly using its advertised schema. First agentId=knowledge, label=${tag}-alpha, model=${model}; ask the child to calculate 63 minus 8 and respond ALPHA=<integer>. Second agentId=reflection, label=${tag}-beta, model=${model}; ask the child to calculate 31 times 3 minus 8 and respond BETA=<integer>. Tell both children to return their answer directly without tools, make no changes, and post nowhere. Use cleanup=keep on both. After spawning both, use sessions_yield to wait. Return JSON with the two integers from the child results. Never guess the results and do not use Workboard, shell, files, browser, search or messaging.`;
    const key = `agent:executive:${tag}`;
    const r = cli(['agent', '--agent', 'executive', '--session-key', key, '--model', model, '--thinking', 'off', '--timeout', '240', '--message', prompt, '--json'], 320000);
    console.log(JSON.stringify({phase: 'executive', key, ...r}));
    if (r.exit !== 0) throw new Error('Executive turn failed');
    const sessions = cli(['gateway', 'call', 'sessions.list', '--params', JSON.stringify({activeMinutes: 20, limit: 100}), '--json']);
    let matching = [];
    try {
        const parsed = JSON.parse(sessions.stdout);
        matching = (parsed.sessions || []).filter(s => JSON.stringify(s).includes(tag) || s.key === key);
    } catch {}
    console.log(JSON.stringify({phase: 'session_evidence', exit: sessions.exit, matching, error: sessions.exit === 0 ? undefined : sessions.stderr}));
    if (sessions.exit !== 0 || !matching.length) throw new Error('Missing gateway session inventory');
    for (const child of matching.filter(s => s.key?.includes(':subagent:'))) {
        const history = cli(['gateway', 'call', 'sessions.history', '--params', JSON.stringify({sessionKey: child.key, limit: 10}), '--json']);
        console.log(JSON.stringify({phase: 'child_history', child: child.key, ...history}));
    }
}

try {
    run();
} catch (error) {
    console.error(error.message);
    process.exitCode = 1;
} finally {
    restore();
}
