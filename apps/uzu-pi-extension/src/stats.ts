import type { ChatReply } from "@trymirai/uzu";

export const STATS_ENTRY_TYPE = "uzu-stats";

/**
 * Local inference is fast enough that a regression hides inside a turn nobody times. The engine
 * already measures every reply; the adapter keeps the last few and puts them where a request is
 * finishing, so an unexpectedly slow turn is visible while it happens instead of after the fact.
 */
export interface RequestStats {
  readonly model: string;
  /** Wall clock in milliseconds since the epoch, when the request last reported. */
  readonly at: number;
  /** Engine seconds for the whole reply, or the adapter's own seconds when no reply arrived. */
  readonly seconds: number;
  readonly timeToFirstToken?: number;
  readonly prefillTokensPerSecond?: number;
  readonly generateTokensPerSecond?: number;
  readonly input: number;
  readonly cached: number;
  readonly output: number;
  readonly stopReason: string;
  readonly error?: string;
}

/** What the adapter knows about a request that a finished reply cannot describe. */
export interface RequestOutcome {
  readonly stopReason: string;
  readonly error?: string;
}

/** Reads a persisted `uzu-stats` session entry, which may be anything by the time it is read. */
function parseStatsEntry(data: unknown): RequestStats | undefined {
  if (!data || typeof data !== "object") return undefined;
  const value = data as Record<string, unknown>;
  const finite = (field: unknown): field is number =>
    typeof field === "number" && Number.isFinite(field);
  const optionalFinite = (field: unknown): number | undefined =>
    finite(field) ? field : undefined;
  if (
    typeof value.model !== "string" ||
    !finite(value.at) ||
    !finite(value.seconds) ||
    !finite(value.input) ||
    !finite(value.cached) ||
    !finite(value.output) ||
    typeof value.stopReason !== "string"
  ) {
    return undefined;
  }
  return {
    model: value.model,
    at: value.at,
    seconds: value.seconds,
    timeToFirstToken: optionalFinite(value.timeToFirstToken),
    prefillTokensPerSecond: optionalFinite(value.prefillTokensPerSecond),
    generateTokensPerSecond: optionalFinite(value.generateTokensPerSecond),
    input: value.input,
    cached: value.cached,
    output: value.output,
    stopReason: value.stopReason,
    error: typeof value.error === "string" ? value.error : undefined,
  };
}

/** Maps one engine reply onto the numbers worth watching. `elapsed` covers requests that never replied. */
export function sample(
  model: string,
  reply: ChatReply | undefined,
  elapsed: number,
  outcome: RequestOutcome,
): RequestStats {
  const stats = reply?.stats;
  return {
    model,
    at: Date.now(),
    seconds: stats?.duration ?? elapsed,
    timeToFirstToken: stats?.timeToFirstToken ?? undefined,
    prefillTokensPerSecond: stats?.prefillTokensPerSecond ?? undefined,
    generateTokensPerSecond: stats?.generateTokensPerSecond ?? undefined,
    input: stats?.tokensCountInput ?? 0,
    cached: stats?.tokensCountInputCached ?? 0,
    output: stats?.tokensCountOutput ?? 0,
    ...outcome,
  };
}

function count(value: number): string {
  if (value < 1000) return `${value}`;
  if (value < 10_000) return `${(value / 1000).toFixed(1)}k`;
  if (value < 1_000_000) return `${Math.round(value / 1000)}k`;
  return `${(value / 1_000_000).toFixed(1)}M`;
}

function rate(value: number | undefined): string {
  return value === undefined ? "-" : value.toFixed(1);
}

function seconds(value: number | undefined): string {
  return value === undefined ? "-" : `${value.toFixed(2)}s`;
}

function clock(at: number): string {
  return new Date(at).toISOString().slice(11, 19);
}

function median(values: readonly number[]): number {
  if (!values.length) return 0;
  const sorted = [...values].sort((left, right) => left - right);
  const middle = sorted.length >> 1;
  return sorted.length % 2
    ? sorted[middle]!
    : (sorted[middle - 1]! + sorted[middle]!) / 2;
}

function describe(stats: RequestStats, includeTokens: boolean): string {
  if (stats.error) return `failed after ${seconds(stats.seconds)}`;
  // Before the first token there are no rates yet.
  const rates =
    stats.timeToFirstToken === undefined
      ? ["prefilling"]
      : [
          `${rate(stats.generateTokensPerSecond)} t/s`,
          `${rate(stats.prefillTokensPerSecond)} t/s prefill`,
          `ttft ${seconds(stats.timeToFirstToken)}`,
        ];
  const tokens = includeTokens
    ? [
        `${count(stats.input + stats.cached)} in (${count(stats.cached)} cached)`,
        `${count(stats.output)} out`,
      ]
    : [];
  return [
    ...rates,
    ...tokens,
    stats.stopReason === "aborted" ? "aborted" : undefined,
  ]
    .filter((part): part is string => part !== undefined)
    .join(" • ");
}

/**
 * The compact line for Pi's footer status. Pi's footer already displays the active model, token
 * totals, and cache hit rate, so this adds only inference speed and error/abort state.
 */
export function formatStatus(stats: RequestStats): string {
  const description = describe(stats, false);
  return stats.error ? `${description}: ${stats.error}` : description;
}

function summarize(samples: readonly RequestStats[]): string {
  const finished = samples.filter((stats) => !stats.error);
  const rates = finished
    .map((stats) => stats.generateTokensPerSecond)
    .filter((value): value is number => value !== undefined);
  const prefills = finished
    .map((stats) => stats.prefillTokensPerSecond)
    .filter((value): value is number => value !== undefined);
  const failed = samples.length - finished.length;
  const parts = [
    `${samples.length} request${samples.length === 1 ? "" : "s"}`,
    rates.length
      ? `decode ${median(rates).toFixed(1)} t/s median (min ${rates.reduce((least, rate) => Math.min(least, rate)).toFixed(1)}, max ${rates.reduce((most, rate) => Math.max(most, rate)).toFixed(1)})`
      : undefined,
    prefills.length
      ? `prefill ${median(prefills).toFixed(1)} t/s median`
      : undefined,
    failed ? `${failed} failed` : undefined,
  ];
  return parts.filter((part): part is string => part !== undefined).join(" • ");
}

/**
 * The report of `/uzu stats`: the latest `count` requests in the order they were made, so that the
 * newest sits nearest the prompt, above a summary of every request.
 */
export function formatReport(
  samples: readonly RequestStats[],
  count: number,
): string[] {
  if (!samples.length) return ["No Uzu requests yet."];
  return [
    ...samples
      .slice(Math.max(0, samples.length - count))
      .map(
        (stats) =>
          `${clock(stats.at)}  ${stats.model}  ${describe(stats, true)}${stats.error ? `: ${stats.error}` : ""}`,
      ),
    summarize(samples),
  ];
}

/**
 * The requests recorded on a session branch, oldest first. The session is the only place they are
 * kept: whatever shows them reads them from there.
 */
export function recordedStats(
  branch: readonly { type: string; customType?: string; data?: unknown }[],
): RequestStats[] {
  return branch.flatMap((entry) => {
    if (entry.type !== "custom" || entry.customType !== STATS_ENTRY_TYPE)
      return [];
    const stats = parseStatsEntry(entry.data);
    return stats ? [stats] : [];
  });
}

/**
 * What the footer shows: the request being served, or else the one that finished last. A finished
 * request is handed to `onRecord` to be kept, and nothing more of it stays here.
 */
export class RequestMonitor {
  private current?: RequestStats;
  private finished?: RequestStats;

  constructor(
    private readonly onChange?: () => void,
    private readonly onRecord?: (stats: RequestStats) => void,
  ) {}

  /** Publishes in-progress numbers, which are not recorded. */
  observe(stats: RequestStats): void {
    this.current = stats;
    this.onChange?.();
  }

  record(stats: RequestStats): void {
    this.current = undefined;
    this.finished = stats;
    this.onRecord?.(stats);
    this.onChange?.();
  }

  /** Shows the last request of the branch the session is on now, which is already recorded. */
  show(finished: RequestStats | undefined): void {
    this.current = undefined;
    this.finished = finished;
    this.onChange?.();
  }

  get latest(): RequestStats | undefined {
    return this.current ?? this.finished;
  }
}
