import assert from "node:assert/strict";
import { test } from "node:test";
import {
  RequestLog,
  formatReport,
  formatStatus,
  parseStatsEntry,
  type RequestStats,
} from "../src/stats.js";

const stats = (overrides: Partial<RequestStats> = {}): RequestStats => ({
  model: "Qwen4-35B-A3B-M",
  at: Date.UTC(2026, 11, 11, 1, 2, 3),
  seconds: 8.5,
  timeToFirstToken: 0.31,
  prefillTokensPerSecond: 512.34,
  generateTokensPerSecond: 14.16,
  input: 12_000,
  cached: 11_500,
  output: 340,
  stopReason: "stop",
  ...overrides,
});

test("the status line leads with the rates and omits footer-duplicated counts", () => {
  assert.equal(
    formatStatus(stats()),
    "14.2 t/s • 512.3 t/s prefill • ttft 0.31s",
  );
  assert.match(
    formatStatus(stats({ generateTokensPerSecond: undefined })),
    /^- t\/s • /,
  );
  assert.equal(
    formatStatus(stats({ timeToFirstToken: undefined })),
    "prefilling",
  );
  assert.match(formatStatus(stats({ stopReason: "aborted" })), / • aborted$/);
  assert.equal(
    formatStatus(
      stats({
        error: "context_length_exceeded: Uzu input exceeds the context window",
      }),
    ),
    "failed after 8.50s: context_length_exceeded: Uzu input exceeds the context window",
  );
});

test("the report lists the newest request first and summarizes what is worth comparing", () => {
  assert.deepEqual(formatReport([]), ["No Uzu requests yet."]);
  const log = new RequestLog(10);
  log.record(stats());
  log.record(
    stats({
      at: Date.UTC(2026, 11, 11, 1, 4, 5),
      generateTokensPerSecond: 9.4,
      prefillTokensPerSecond: 300,
      input: 1000,
      cached: 0,
      output: 12,
      stopReason: "error",
      error: "Uzu rejected the request",
    }),
  );
  const lines = formatReport(log.history);
  assert.match(
    lines[0]!,
    /^01:04:05  Qwen4-35B-A3B-M  failed after 8\.50s: Uzu rejected the request$/,
  );
  assert.match(
    lines[1]!,
    /^01:02:03  Qwen4-35B-A3B-M  14\.2 t\/s • 512\.3 t\/s prefill • ttft 0\.31s • 24k in \(12k cached\) • 340 out$/,
  );
  assert.equal(
    lines[2],
    "2 requests • decode 14.2 t/s median (min 14.2, max 14.2) • prefill 512.3 t/s median • 1 failed",
  );
});

test("the log keeps a bounded tail, notifies persistence on record, and replaces without re-persisting", () => {
  let reports = 0;
  const persisted: RequestStats[] = [];
  const log = new RequestLog(
    2,
    () => reports++,
    (entry) => persisted.push(entry),
  );
  log.observe(stats({ generateTokensPerSecond: 1 }));
  assert.equal(log.latest?.generateTokensPerSecond, 1);
  assert.equal(log.history.length, 0);
  assert.equal(persisted.length, 0);
  log.record(stats({ generateTokensPerSecond: 2 }));
  log.record(stats({ generateTokensPerSecond: 3 }));
  log.record(stats({ generateTokensPerSecond: 4 }));
  assert.deepEqual(
    log.history.map((entry) => entry.generateTokensPerSecond),
    [3, 4],
  );
  assert.equal(persisted.length, 3);
  assert.equal(log.latest?.generateTokensPerSecond, 4);
  log.replace([
    stats({ generateTokensPerSecond: 10 }),
    stats({ generateTokensPerSecond: 20 }),
    stats({ generateTokensPerSecond: 30 }),
  ]);
  assert.deepEqual(
    log.history.map((entry) => entry.generateTokensPerSecond),
    [20, 30],
  );
  assert.equal(persisted.length, 3);
  assert.ok(reports > 4);
  assert.deepEqual(parseStatsEntry(stats()), {
    ...stats(),
    error: undefined,
  });
  assert.equal(parseStatsEntry(null), undefined);
  assert.equal(parseStatsEntry({ model: 123 }), undefined);
});
