import assert from "node:assert/strict";
import { test } from "node:test";
import {
  RequestMonitor,
  STATS_ENTRY_TYPE,
  formatReport,
  formatStatus,
  recordedStats,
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

test("the report lists the latest requests, newest last, above a summary of all of them", () => {
  assert.deepEqual(formatReport([], 5), ["No Uzu requests yet."]);
  const history = [
    stats({ generateTokensPerSecond: 20 }),
    stats(),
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
  ];
  const lines = formatReport(history, 2);
  assert.equal(lines.length, 3);
  assert.match(
    lines[0]!,
    /^01:02:03  Qwen4-35B-A3B-M  14\.2 t\/s • 512\.3 t\/s prefill • ttft 0\.31s • 24k in \(12k cached\) • 340 out$/,
  );
  assert.match(
    lines[1]!,
    /^01:04:05  Qwen4-35B-A3B-M  failed after 8\.50s: Uzu rejected the request$/,
  );
  // The summary is of every request, however few are listed.
  const summary =
    "3 requests • decode 17.1 t/s median (min 14.2, max 20.0) • prefill 512.3 t/s median • 1 failed";
  assert.equal(lines[2], summary);
  assert.deepEqual(formatReport(history, 1), [lines[1], summary]);
  assert.equal(formatReport(history, 50).length, 4);
});

test("the monitor shows the request in progress or the last finished one, and keeps no history", () => {
  let reports = 0;
  const persisted: RequestStats[] = [];
  const monitor = new RequestMonitor(
    () => reports++,
    (entry) => persisted.push(entry),
  );
  const speed = () => monitor.latest?.generateTokensPerSecond;
  assert.equal(speed(), undefined);
  monitor.observe(stats({ generateTokensPerSecond: 1 }));
  assert.equal(speed(), 1);
  assert.equal(persisted.length, 0);
  monitor.record(stats({ generateTokensPerSecond: 2 }));
  monitor.record(stats({ generateTokensPerSecond: 3 }));
  assert.equal(speed(), 3);
  assert.deepEqual(
    persisted.map((entry) => entry.generateTokensPerSecond),
    [2, 3],
  );
  // Another branch has its own last request, which is recorded there already.
  monitor.observe(stats({ generateTokensPerSecond: 4 }));
  monitor.show(stats({ generateTokensPerSecond: 30 }));
  assert.equal(speed(), 30);
  monitor.show(undefined);
  assert.equal(speed(), undefined);
  assert.equal(persisted.length, 2);
  assert.equal(reports, 6);
});

test("recorded requests are read from the session branch, whatever else it holds", () => {
  const entry = (data: unknown, customType = STATS_ENTRY_TYPE) => ({
    type: "custom",
    customType,
    data,
  });
  assert.deepEqual(
    recordedStats([
      { type: "message" },
      entry(stats({ output: 1 })),
      entry(stats({ output: 2 }), "someone-elses"),
      entry(null),
      entry({ model: 123 }),
      entry({ ...stats({ output: 3 }), error: 7, extra: true }),
    ]),
    [
      { ...stats({ output: 1 }), error: undefined },
      { ...stats({ output: 3 }), error: undefined },
    ],
  );
});
