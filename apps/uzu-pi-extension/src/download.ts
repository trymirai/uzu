import {
  DownloadPhaseError,
  DownloadPhaseWaiting,
  type DownloadState,
  type Engine,
  type Model,
} from "@trymirai/uzu";
import { abortable } from "./abort.js";

/** Work on a model's files that is under way. */
export interface Work {
  readonly model: Model;
  /** The latest state of a download; absent while the model is being deleted. */
  readonly state?: DownloadState;
}

/** How the work on a model ended. */
export interface Settled {
  readonly model: Model;
  /** Where the model's files stand now, unless the engine could not say. */
  readonly state?: DownloadState;
  readonly error?: unknown;
  /** Whether someone asked for this download by name. */
  readonly requested: boolean;
}

type Listener = (settled?: Settled) => void;

export function formatBytes(bytes: number): string {
  return bytes >= 1e9
    ? `${(bytes / 1e9).toFixed(1)} GB`
    : `${Math.round(bytes / 1e6)} MB`;
}

/** How far a download is, as `42% (7.7 GB of 18.4 GB)`. */
export function formatProgress(state: DownloadState): string {
  const percent = `${Math.round(state.progress * 100)}%`;
  return state.totalBytes
    ? `${percent} (${formatBytes(state.downloadedBytes)} of ${formatBytes(state.totalBytes)})`
    : percent;
}

export function describeWork({ model, state }: Work): string {
  if (!state) return `Deleting ${model.name}`;
  return state.phase instanceof DownloadPhaseWaiting
    ? `Waiting for another app to release ${model.name}`
    : `Downloading ${model.name}: ${formatProgress(state)}`;
}

/**
 * The downloads and deletions of this process. They belong to it rather than to the request or
 * command that began them: whoever needs a model waits for the one download of it, and it goes on
 * when they stop waiting.
 */
export class Downloads {
  private readonly downloads = new Map<
    string,
    { started: Promise<void>; settled: Promise<DownloadState> }
  >();
  private readonly work = new Map<string, Work>();
  private readonly deleting = new Map<string, Model>();
  private readonly requested = new Set<string>();
  private readonly listeners = new Set<Listener>();

  constructor(
    private readonly engine: () => Promise<
      Pick<Engine, "download" | "downloader">
    >,
  ) {}

  get active(): readonly Work[] {
    return [
      ...[...this.work.values()].filter(
        ({ model }) => !this.deleting.has(model.identifier),
      ),
      ...[...this.deleting.values()].map((model) => ({ model })),
    ];
  }

  /** Calls the listener whenever work advances, and with how it ended when it does. */
  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private publish(settled?: Settled) {
    for (const listener of this.listeners) listener(settled);
  }

  async state(model: Model): Promise<DownloadState> {
    return (await this.engine()).downloader(model).state;
  }

  isDownloading(model: Model): boolean {
    return this.downloads.has(model.identifier);
  }

  /** Whether the model's files are on their way out, so that nothing should start using them. */
  isDeleting(model: Model): boolean {
    return this.deleting.has(model.identifier);
  }

  /** Whether the download was asked for by name, so that only a request to stop it ends it. */
  isRequested(model: Model): boolean {
    return this.requested.has(model.identifier);
  }

  /**
   * Starts the model's download, or continues it from where it stopped, and resolves with the
   * state it ends in: downloaded, stopped, or failed.
   */
  download(model: Model, requested = false): Promise<DownloadState> {
    const id = model.identifier;
    if (requested) this.requested.add(id);
    let download = this.downloads.get(id);
    if (!download) {
      const states = this.engine().then((engine) => engine.download(model));
      const settled = (async () => {
        const stream = await states;
        for (let state; (state = await stream.next()) !== null; ) {
          this.work.set(id, { model, state });
          this.publish();
        }
        return this.state(model);
      })();
      download = {
        started: states.then(
          () => {},
          () => {},
        ),
        settled,
      };
      this.downloads.set(id, download);
      const finish = (outcome: Pick<Settled, "state" | "error">) => {
        const requested = this.requested.has(id);
        this.requested.delete(id);
        this.downloads.delete(id);
        this.work.delete(id);
        this.publish({ model, ...outcome, requested });
      };
      settled.then(
        (state) => finish({ state }),
        (error: unknown) => finish({ error }),
      );
    }
    return download.settled;
  }

  /** Resolves once every download asked for so far has started, or has failed to. */
  async whenStarted(): Promise<void> {
    await Promise.all(
      [...this.downloads.values()].map(({ started }) => started),
    );
  }

  /** Stops the model's download. What it fetched is kept, and downloading again continues from it. */
  async stop(model: Model): Promise<void> {
    // Stopping waits for the download to have started, so that a late start cannot revive it.
    await this.downloads.get(model.identifier)?.started;
    await (await this.engine()).downloader(model).stop();
  }

  /**
   * Removes the model's files, stopping its download first. The engine waits until nothing uses
   * the model, in this process or another, so `letGo` is where the caller gives up its own use.
   * The model counts as being deleted from the start, which keeps new users away meanwhile.
   */
  async delete(
    model: Model,
    letGo: () => Promise<void> = async () => {},
  ): Promise<void> {
    const id = model.identifier;
    this.deleting.set(id, model);
    this.publish();
    let error: unknown;
    try {
      await this.downloads.get(id)?.started;
      await letGo();
      await (await this.engine()).downloader(model).delete();
    } catch (failure) {
      error = failure;
    }
    this.deleting.delete(id);
    this.publish({
      model,
      state: await this.state(model).catch(() => undefined),
      error,
      requested: false,
    });
    if (error !== undefined) throw error;
  }
}

/**
 * Makes sure the model a request is about to use is on disk, downloading it if it is not. A
 * download the request had to begin is told to `onStart`, and stops when the request is cancelled;
 * one that was asked for by name is only waited for.
 */
export async function ensureDownloaded(
  downloads: Pick<
    Downloads,
    | "state"
    | "isDeleting"
    | "isDownloading"
    | "isRequested"
    | "download"
    | "stop"
  >,
  model: Model,
  signal?: AbortSignal,
  onStart?: (state: DownloadState) => void,
): Promise<void> {
  if (!model.isDownloadable) return;
  if (downloads.isDeleting(model))
    throw new Error(`${model.name} is being deleted`);
  signal?.throwIfAborted();
  const before = await downloads.state(model);
  if (before.isDownloaded) return;
  signal?.throwIfAborted();
  const began = !downloads.isDownloading(model);
  if (began) onStart?.(before);
  let state: DownloadState;
  try {
    state = await abortable(downloads.download(model), signal);
  } catch (error) {
    // Whatever stopping it says, the request ends with what went wrong first.
    if (began && !downloads.isRequested(model))
      await downloads.stop(model).catch(() => {});
    throw error;
  }
  if (state.phase instanceof DownloadPhaseError)
    throw new Error(`Downloading ${model.name} failed: ${state.phase.message}`);
  if (!state.isDownloaded)
    throw new Error(`The download of ${model.name} was stopped`);
}
