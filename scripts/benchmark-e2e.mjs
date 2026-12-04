#!/usr/bin/env node

import { spawn, execFileSync } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(scriptDir, "..");
const defaultOutputRoot = path.join(repoRoot, "artifacts", "benchmarks");

const metricNames = ["qps", "p50Ms", "p95Ms", "p99Ms", "http429", "errors"];
const memoryNames = ["idleMb", "peakMb", "postLoadMb", "warmupHighWaterMb"];

function usage() {
  return `Usage:
  node scripts/benchmark-e2e.mjs run [options]
  node scripts/benchmark-e2e.mjs compare <before> <after> [options]

Commands:
  run       Run the ignored ai-server release benchmark one or more times.
  compare   Compare two summary.json files or benchmark output directories.

Run options:
  --label <name>          Result label, used in the output directory (default: run).
  --runs <n>              Measured runs (default: 3).
  --warmup <n>            Unmeasured warmup runs (default: 1).
  --out <dir>             Output directory (default: artifacts/benchmarks/<time>-<label>).
  --repo <path>           Checkout to benchmark (default: this repository).
  --database-url <url>    PostgreSQL URL (default: DATABASE_URL).
  --redis-url <url>       Redis URL (default: REDIS_URL; omit for memory limiter).
  --package <name>        Cargo package (default: ai-server).
  --test <name>           Test name (default: saas_gateway_release_benchmark).
  --timeout-ms <n>        Per-run timeout (default: 600000).
  -h, --help              Show this help.

Compare options:
  --out <file>            Write the Markdown comparison to a file instead of stdout.
  -h, --help              Show this help.

The runner never prints DATABASE_URL or REDIS_URL. It records only whether they
were configured. PostgreSQL must already be running and migrated by sqlx::test.
`;
}

function parseOptions(args, valueOptions, booleanOptions = new Set()) {
  const options = {};
  const positional = [];
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index];
    if (arg === "-h" || arg === "--help") {
      options.help = true;
      continue;
    }
    if (booleanOptions.has(arg)) {
      options[arg.slice(2)] = true;
      continue;
    }
    if (valueOptions.has(arg)) {
      const value = args[index + 1];
      if (!value || value.startsWith("--")) {
        throw new Error(`Missing value for ${arg}`);
      }
      options[arg.slice(2)] = value;
      index += 1;
      continue;
    }
    if (arg.startsWith("-")) {
      throw new Error(`Unknown option: ${arg}`);
    }
    positional.push(arg);
  }
  return { options, positional };
}

function integerOption(value, name, minimum) {
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed < minimum) {
    throw new Error(`${name} must be an integer >= ${minimum}`);
  }
  return parsed;
}

function safeTimestamp(date = new Date()) {
  return date.toISOString().replace(/[:.]/g, "-");
}

function capture(file, args, cwd = repoRoot) {
  return execFileSync(file, args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
}

function safeCapture(file, args, cwd = repoRoot) {
  try {
    return capture(file, args, cwd);
  } catch {
    return "unavailable";
  }
}

async function collectMetadata(targetRoot) {
  const commit = safeCapture("git", ["rev-parse", "HEAD"], targetRoot);
  const branch = safeCapture("git", ["rev-parse", "--abbrev-ref", "HEAD"], targetRoot);
  const status = safeCapture("git", ["status", "--porcelain"], targetRoot);
  const cargoVersion = safeCapture("cargo", ["--version"], targetRoot);
  const rustcVersion = safeCapture("rustc", ["--version"], targetRoot);
  return {
    timestamp: new Date().toISOString(),
    commit,
    branch,
    dirty: status !== "unavailable" && status.length > 0,
    changedFiles: status === "unavailable" ? null : status.split(/\r?\n/).filter(Boolean).length,
    platform: `${os.platform()} ${os.release()} ${os.arch()}`,
    cpu: os.cpus()[0]?.model ?? "unavailable",
    logicalCores: os.cpus().length,
    totalMemoryMiB: Math.round(os.totalmem() / 1024 / 1024),
    node: process.version,
    cargo: cargoVersion,
    rustc: rustcVersion,
  };
}

function killTree(child) {
  if (!child.pid) return;
  if (process.platform === "win32") {
    const killer = spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], {
      stdio: "ignore",
      windowsHide: true,
    });
    killer.on("error", () => {});
    return;
  }
  try {
    process.kill(-child.pid, "SIGTERM");
  } catch {
    try {
      child.kill("SIGTERM");
    } catch {
      // The process may already have exited.
    }
  }
}

function redactSecrets(output, secrets) {
  let redacted = output;
  for (const [index, secret] of secrets.filter(Boolean).entries()) {
    redacted = redacted.replaceAll(secret, `[redacted connection ${index + 1}]`);
  }
  return redacted;
}

async function runProcess(command, args, env, logPath, timeoutMs, cwd, secrets) {
  const child = spawn(command, args, {
    cwd,
    env,
    stdio: ["ignore", "pipe", "pipe"],
    detached: process.platform !== "win32",
    windowsHide: true,
  });
  let output = "";
  let timedOut = false;
  const append = (chunk) => {
    output += chunk.toString();
  };
  child.stdout.on("data", append);
  child.stderr.on("data", append);
  const timer = setTimeout(() => {
    timedOut = true;
    killTree(child);
  }, timeoutMs);

  const exit = await new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code, signal) => resolve({ code, signal }));
  }).finally(() => clearTimeout(timer));
  output = redactSecrets(output, secrets);
  await writeFile(logPath, output, "utf8");
  if (timedOut) {
    throw new Error(`Benchmark timed out after ${timeoutMs} ms. Log: ${logPath}`);
  }
  if (exit.code !== 0) {
    throw new Error(
      `Benchmark failed with code ${exit.code ?? "signal"} (${exit.signal ?? "none"}). Log: ${logPath}`,
    );
  }
  return output;
}

function parseBenchmark(output) {
  const stages = [];
  const rowPattern = /^\|\s*(\d+\.\s*[^|]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*$/;
  for (const line of output.split(/\r?\n/)) {
    const match = line.match(rowPattern);
    if (!match) continue;
    stages.push({
      stage: match[1].replace(/^\d+\.\s*/, "").trim(),
      concurrency: Number(match[2]),
      requests: Number(match[3]),
      qps: Number(match[4]),
      p50Ms: Number(match[5]),
      p95Ms: Number(match[6]),
      p99Ms: Number(match[7]),
      http429: Number(match[8]),
      errors: Number(match[9]),
    });
  }
  if (stages.length === 0) {
    throw new Error("No benchmark result rows were found in the output.");
  }

  const memoryMatch = output.match(
    /process_memory_mib\s+idle_mb=([\d.]+)\s+peak_mb=([\d.]+)\s+post_load_mb=([\d.]+)\s+warmup_high_water_mb=([\d.]+)/,
  );
  const memory = memoryMatch
    ? {
        idleMb: Number(memoryMatch[1]),
        peakMb: Number(memoryMatch[2]),
        postLoadMb: Number(memoryMatch[3]),
        warmupHighWaterMb: Number(memoryMatch[4]),
      }
    : null;
  return { stages, memory };
}

function stats(values) {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
  return { min: sorted[0], median, max: sorted[sorted.length - 1] };
}

function aggregate(runs) {
  const stageNames = [...new Set(runs.flatMap((run) => run.stages.map((stage) => stage.stage)))];
  const stages = stageNames.map((stage) => {
    const samples = runs
      .map((run) => run.stages.find((candidate) => candidate.stage === stage))
      .filter(Boolean);
    const result = { stage, samples: samples.length };
    for (const metric of metricNames) {
      result[metric] = stats(samples.map((sample) => sample[metric]));
    }
    return result;
  });
  const memorySamples = runs.map((run) => run.memory).filter(Boolean);
  const memory = memorySamples.length
    ? Object.fromEntries(memoryNames.map((name) => [name, stats(memorySamples.map((sample) => sample[name]))]))
    : null;
  return { stages, memory };
}

function formatNumber(value, digits = 2) {
  return Number.isFinite(value) ? value.toFixed(digits) : "n/a";
}

function renderReport(summary) {
  const lines = [
    `# Benchmark report: ${summary.label}`,
    "",
    `- Generated: ${summary.metadata.timestamp}`,
    `- Commit: \`${summary.metadata.commit}\``,
    `- Branch: \`${summary.metadata.branch}\``,
    `- Dirty worktree: ${summary.metadata.dirty ? "yes" : "no"}`,
    `- Platform: ${summary.metadata.platform}`,
    `- CPU: ${summary.metadata.cpu} (${summary.metadata.logicalCores} logical cores)`,
    `- Measured runs: ${summary.config.runs}; warmup runs: ${summary.config.warmup}`,
    `- PostgreSQL: ${summary.config.database}; Redis: ${summary.config.redis}`,
    "",
    "## Aggregated results",
    "",
    "| Stage | Samples | QPS median | P50 ms median | P95 ms median | P99 ms median | Errors min–max |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
  ];
  for (const stage of summary.aggregate.stages) {
    lines.push(
      `| ${stage.stage} | ${stage.samples} | ${formatNumber(stage.qps?.median)} | ${formatNumber(stage.p50Ms?.median)} | ${formatNumber(stage.p95Ms?.median)} | ${formatNumber(stage.p99Ms?.median)} | ${stage.errors?.min === stage.errors?.max ? stage.errors?.min : `${stage.errors?.min}-${stage.errors?.max}`} |`,
    );
  }
  if (summary.aggregate.memory) {
    lines.push(
      "",
      "## Process memory (MiB)",
      "",
      "| Metric | Min | Median | Max |",
      "| --- | ---: | ---: | ---: |",
    );
    for (const name of memoryNames) {
      const value = summary.aggregate.memory[name];
      lines.push(`| ${name} | ${formatNumber(value?.min)} | ${formatNumber(value?.median)} | ${formatNumber(value?.max)} |`);
    }
  }
  lines.push(
    "",
    "## Raw runs",
    "",
    "| Run | Stage | QPS | P50 ms | P95 ms | P99 ms | HTTP 429 | Errors |",
    "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
  );
  for (const run of summary.runs) {
    for (const stage of run.stages) {
      lines.push(
        `| ${run.index} | ${stage.stage} | ${formatNumber(stage.qps)} | ${formatNumber(stage.p50Ms)} | ${formatNumber(stage.p95Ms)} | ${formatNumber(stage.p99Ms)} | ${stage.http429} | ${stage.errors} |`,
      );
    }
  }
  return `${lines.join("\n")}\n`;
}

async function runBenchmark(args) {
  const { options, positional } = parseOptions(
    args,
    new Set(["--label", "--runs", "--warmup", "--out", "--repo", "--database-url", "--redis-url", "--package", "--test", "--timeout-ms"]),
  );
  if (options.help) {
    process.stdout.write(usage());
    return;
  }
  if (positional.length > 0) {
    throw new Error(`Unexpected positional arguments: ${positional.join(" ")}`);
  }

  const label = options.label ?? "run";
  if (!/^[A-Za-z0-9._-]+$/.test(label)) {
    throw new Error("--label may contain only letters, numbers, dots, underscores, and hyphens");
  }
  const runs = integerOption(options.runs ?? "3", "--runs", 1);
  const warmup = integerOption(options.warmup ?? "1", "--warmup", 0);
  const timeoutMs = integerOption(options.timeoutMs ?? "600000", "--timeout-ms", 1000);
  const packageName = options.package ?? "ai-server";
  const testName = options.test ?? "saas_gateway_release_benchmark";
  const databaseUrl = options["database-url"] ?? process.env.DATABASE_URL;
  const redisUrl = options["redis-url"] ?? process.env.REDIS_URL;
  if (!databaseUrl) {
    throw new Error("DATABASE_URL is required. Pass --database-url or set the environment variable.");
  }

  const targetRoot = path.resolve(process.cwd(), options.repo ?? repoRoot);
  const outDir = path.resolve(
    process.cwd(),
    options.out ?? path.join(defaultOutputRoot, `${safeTimestamp()}-${label}`),
  );
  await mkdir(outDir, { recursive: true });
  const metadata = await collectMetadata(targetRoot);
  const env = { ...process.env, SQLX_OFFLINE: "true", DATABASE_URL: databaseUrl };
  if (redisUrl) env.REDIS_URL = redisUrl;
  const cargoArgs = [
    "test",
    "--release",
    "-p",
    packageName,
    testName,
    "--",
    "--ignored",
    "--nocapture",
    "--test-threads=1",
  ];

  console.log(`Output: ${outDir}`);
  console.log(`Commit: ${metadata.commit}${metadata.dirty ? " (dirty)" : ""}`);
  console.log(`Warmup: ${warmup}; measured runs: ${runs}`);
  console.log(`Redis: ${redisUrl ? "configured" : "memory fallback"}`);

  const results = [];
  for (let index = 0; index < warmup + runs; index += 1) {
    const measured = index >= warmup;
    const runNumber = measured ? index - warmup + 1 : index + 1;
    const kind = measured ? "run" : "warmup";
    const logPath = path.join(outDir, `${kind}-${runNumber}.log`);
    console.log(`[${kind} ${runNumber}/${measured ? runs : warmup}] cargo test --release ...`);
    const output = await runProcess(
      "cargo",
      cargoArgs,
      env,
      logPath,
      timeoutMs,
      targetRoot,
      [databaseUrl, redisUrl],
    );
    const parsed = parseBenchmark(output);
    if (measured) results.push({ index: runNumber, ...parsed });
  }

  const summary = {
    schemaVersion: 1,
    label,
    metadata,
    config: {
      package: packageName,
      test: testName,
      runs,
      warmup,
      timeoutMs,
      database: "configured",
      redis: redisUrl ? "configured" : "memory",
    },
    aggregate: aggregate(results),
    runs: results,
  };
  await writeFile(path.join(outDir, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  await writeFile(path.join(outDir, "report.md"), renderReport(summary), "utf8");
  console.log(`Summary: ${path.join(outDir, "summary.json")}`);
  console.log(`Report: ${path.join(outDir, "report.md")}`);
}

async function loadSummary(input) {
  const resolved = path.resolve(input);
  try {
    const direct = await readFile(resolved, "utf8");
    return JSON.parse(direct);
  } catch (error) {
    if (error?.code !== "EISDIR" && path.extname(resolved) !== "") throw error;
  }
  const nested = path.join(resolved, "summary.json");
  return JSON.parse(await readFile(nested, "utf8"));
}

function delta(after, before) {
  if (!Number.isFinite(after) || !Number.isFinite(before) || before === 0) return null;
  return ((after - before) / before) * 100;
}

function formatDelta(value) {
  return value === null ? "n/a" : `${value >= 0 ? "+" : ""}${value.toFixed(1)}%`;
}

function renderComparison(before, after) {
  const lines = [
    "# Benchmark comparison",
    "",
    `- Before: \`${before.label}\` at \`${before.metadata.commit}\`${before.metadata.dirty ? " (dirty)" : ""}`,
    `- After: \`${after.label}\` at \`${after.metadata.commit}\`${after.metadata.dirty ? " (dirty)" : ""}`,
    `- Before runs: ${before.config.runs}; after runs: ${after.config.runs}`,
    "",
    "Positive QPS delta is better; negative latency delta is better.",
    "",
    "| Stage | Metric | Before | After | Delta |",
    "| --- | --- | ---: | ---: | ---: |",
  ];
  const beforeStages = new Map(before.aggregate.stages.map((stage) => [stage.stage, stage]));
  const afterStages = new Map(after.aggregate.stages.map((stage) => [stage.stage, stage]));
  const stageNames = [...new Set([...beforeStages.keys(), ...afterStages.keys()])];
  for (const stageName of stageNames) {
    const left = beforeStages.get(stageName);
    const right = afterStages.get(stageName);
    for (const metric of ["qps", "p50Ms", "p95Ms", "p99Ms"]) {
      const beforeValue = left?.[metric]?.median;
      const afterValue = right?.[metric]?.median;
      lines.push(
        `| ${stageName} | ${metric} | ${formatNumber(beforeValue)} | ${formatNumber(afterValue)} | ${formatDelta(delta(afterValue, beforeValue))} |`,
      );
    }
  }
  if (before.aggregate.memory || after.aggregate.memory) {
    lines.push("", "## Process memory (MiB)", "", "| Metric | Before | After | Delta |", "| --- | ---: | ---: | ---: |");
    for (const metric of memoryNames) {
      const beforeValue = before.aggregate.memory?.[metric]?.median;
      const afterValue = after.aggregate.memory?.[metric]?.median;
      lines.push(
        `| ${metric} | ${formatNumber(beforeValue)} | ${formatNumber(afterValue)} | ${formatDelta(delta(afterValue, beforeValue))} |`,
      );
    }
  }
  return `${lines.join("\n")}\n`;
}

async function compareBenchmarks(args) {
  const { options, positional } = parseOptions(args, new Set(["--out"]));
  if (options.help) {
    process.stdout.write(usage());
    return;
  }
  if (positional.length !== 2) {
    throw new Error("compare requires exactly two inputs: <before> <after>");
  }
  const [before, after] = await Promise.all(positional.map(loadSummary));
  const report = renderComparison(before, after);
  if (options.out) {
    const output = path.resolve(options.out);
    await mkdir(path.dirname(output), { recursive: true });
    await writeFile(output, report, "utf8");
    console.log(`Comparison: ${output}`);
    return;
  }
  process.stdout.write(report);
}

async function main() {
  const [command, ...args] = process.argv.slice(2);
  if (!command || command === "-h" || command === "--help" || command === "help") {
    process.stdout.write(usage());
    return;
  }
  if (command === "run") {
    await runBenchmark(args);
    return;
  }
  if (command === "compare") {
    await compareBenchmarks(args);
    return;
  }
  throw new Error(`Unknown command: ${command}`);
}

main().catch((error) => {
  console.error(`Error: ${error.message}`);
  process.exitCode = 1;
});
