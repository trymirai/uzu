import { getSupportedThinkingLevels } from "@earendil-works/pi-ai";
import type { ExtensionCommandContext } from "@earendil-works/pi-coding-agent";
import { DownloadPhaseError, type DownloadState } from "@trymirai/uzu";
import type { Command, Offer } from "./commands.js";
import { formatBytes, formatProgress } from "./download.js";
import type { ModelEntry } from "./models.js";
import type { Runtime } from "./runtime.js";

/** What the `/uzu model` forms need of the session they are typed in. */
export interface ModelCommandsHost {
  readonly runtime: Runtime;
  /** The models the engine lists now. */
  list(): Promise<readonly ModelEntry[]>;
  /** The models Pi lists, for offering them before the engine has listed its own. */
  ids(): readonly string[];
  /** The session's model, when it is one of Uzu's. */
  selected(): string | undefined;
  /** Tells the user how work that outlives its command ended. */
  notify(message: string, kind?: "info" | "warning" | "error"): void;
}

type Context = ExtensionCommandContext;

function failure(action: string, state: DownloadState | undefined): string {
  return state?.phase instanceof DownloadPhaseError
    ? `${action} failed: ${state.phase.message}`
    : `${action} was stopped`;
}

function describeState({ state }: ModelEntry): string {
  if (!state) return "your directory";
  if (state.isDownloaded) return "downloaded";
  if (state.phase instanceof DownloadPhaseError)
    return `download failed: ${state.phase.message}`;
  if (state.isInProgress)
    return `${state.name.toLowerCase()} ${formatProgress(state)}`;
  if (state.isPaused) return `paused at ${formatProgress(state)}`;
  return "not downloaded";
}

function table(rows: readonly (readonly string[])[]): string {
  const widths = rows[0]!.map((_, column) =>
    Math.max(...rows.map((row) => row[column]!.length)),
  );
  return rows
    .map((row) =>
      row
        .map((cell, column) => cell.padEnd(widths[column]!))
        .join("  ")
        .trimEnd(),
    )
    .join("\n");
}

export function modelCommands(host: ModelCommandsHost): Command<Context> {
  const { runtime } = host;
  const describe = (entry: ModelEntry) =>
    runtime.cache.resident === entry.model.identifier
      ? `${describeState(entry)}, loaded`
      : describeState(entry);

  /**
   * The model a form acts on: the one named, or one picked from those the form applies to.
   * `refusal` says why it does not apply to a model.
   */
  const choose = async (
    ctx: Context,
    argument: string | undefined,
    verb: string,
    refusal: (entry: ModelEntry) => string | undefined,
  ): Promise<ModelEntry | undefined> => {
    const entries = await host.list();
    if (argument !== undefined) {
      const entry = entries.find(
        (candidate) => candidate.model.identifier === argument,
      );
      if (!entry) throw new Error(`Uzu has no model ${argument}`);
      const reason = refusal(entry);
      if (reason) throw new Error(`${entry.model.name} ${reason}`);
      return entry;
    }
    const candidates = entries.filter((entry) => !refusal(entry));
    if (!candidates.length) throw new Error(`There is no model to ${verb}`);
    if (!ctx.hasUI) throw new Error(`Name the model to ${verb}`);
    const labels = candidates.map(
      (entry) => `${entry.model.identifier}  (${describe(entry)})`,
    );
    const choice = await ctx.ui.select(`Model to ${verb}`, labels);
    return choice === undefined
      ? undefined
      : candidates[labels.indexOf(choice)];
  };

  const download = async (ctx: Context, entry: ModelEntry, verb: string) => {
    const { model } = entry;
    const done = runtime.downloads.download(model, true);
    if (ctx.hasUI) {
      // The session says how it ends, whichever session that is by then.
      done.catch(() => {});
      const bytes = entry.state?.totalBytes;
      ctx.ui.notify(
        `${verb} ${model.name}${bytes ? ` (${formatBytes(bytes)})` : ""} in the background. /uzu model pause stops it.`,
        "info",
      );
      return;
    }
    // A run without a user ends with its last command, so the command is the download.
    const state = await done;
    if (!state.isDownloaded)
      throw new Error(failure(`Downloading ${model.name}`, state));
  };

  /**
   * A form that acts on one model. The reason it does not apply to a model decides both what the
   * menu offers while the form is typed and what the form says when it is given that model anyway.
   */
  const form = ({
    name,
    description,
    verb = name,
    refusal = () => undefined,
    fallback = () => undefined,
    act,
  }: {
    name: string;
    description: string;
    /** What the form does to a model, where its name does not say it. */
    verb?: string;
    refusal?: (entry: ModelEntry) => string | undefined;
    /** The model meant when none is named; without one, the user picks. */
    fallback?: () => string | undefined;
    act: (ctx: Context, entry: ModelEntry) => unknown;
  }): Command<Context> => ({
    name,
    description,
    argument: {
      name: "model",
      // Typing must not wait for the engine, so before it has listed its models Pi's list is offered.
      values: (): Offer[] =>
        runtime.catalog
          ? [...runtime.catalog.entries.values()]
              .filter((entry) => !refusal(entry))
              .map((entry) => ({
                name: entry.model.identifier,
                description: describe(entry),
              }))
          : host.ids().map((id) => ({ name: id, description: "" })),
    },
    run: async (ctx, argument) => {
      const entry = await choose(ctx, argument ?? fallback(), verb, refusal);
      if (entry) await act(ctx, entry);
    },
  });

  return {
    name: "model",
    description: "manage the models on this device",
    children: [
      {
        name: "list",
        description: "list the models and whether they are downloaded",
        run: async (ctx) => {
          const entries = await host.list();
          const rows = entries.map((entry) => [
            entry.model.identifier,
            describe(entry),
            entry.state?.totalBytes ? formatBytes(entry.state.totalBytes) : "",
          ]);
          const unread = runtime.catalog?.errors ?? [];
          ctx.ui.notify(
            [
              rows.length ? table(rows) : "Uzu lists no models fit for Pi.",
              ...unread.map((error) => `Could not read ${error}`),
            ].join("\n"),
            "info",
          );
        },
      },
      form({
        name: "info",
        description: "show what a model can do and where it stands",
        verb: "describe",
        // Without a name, the model the session uses is the one meant.
        fallback: host.selected,
        act: (ctx, entry) => {
          const { info, state, definition } = entry;
          const parameters = entry.model.properties?.size;
          const rows = [
            ["identifier", entry.model.identifier],
            ["status", describe(entry)],
            ...(state?.totalBytes
              ? [["size", formatBytes(state.totalBytes)]]
              : []),
            ...(parameters
              ? [["parameters", `${parameters / 1e9} billion`]]
              : []),
            ...(entry.model.filesystemPath
              ? [["location", entry.model.filesystemPath]]
              : []),
            [
              "context",
              info.contextLength
                ? `${info.contextLength.toLocaleString("en-US")} tokens`
                : state && !state.isDownloaded
                  ? "known once downloaded"
                  : "no fixed limit",
            ],
            ["input", definition.input.join(", ")],
            ["thinking", getSupportedThinkingLevels(definition).join(", ")],
            [
              "tool calls",
              info.capabilities.supportsMultipleToolCalls
                ? "several per reply"
                : "one per reply",
            ],
            ...(entry.model.quantization
              ? [["quantization", entry.model.quantization.name]]
              : []),
            ["registry", entry.model.registry.name],
          ];
          ctx.ui.notify(`${entry.model.name}\n${table(rows)}`, "info");
        },
      }),
      form({
        name: "download",
        description: "download a model in the background",
        refusal: ({ state }) =>
          !state
            ? "is a directory of yours; there is nothing to download"
            : state.isDownloaded
              ? "is already downloaded"
              : undefined,
        act: (ctx, entry) => download(ctx, entry, "Downloading"),
      }),
      form({
        name: "pause",
        description: "stop a download, keeping what it fetched",
        refusal: ({ state }) =>
          state?.isInProgress ? undefined : "is not downloading",
        act: async (ctx, entry) => {
          await runtime.downloads.stop(entry.model);
          const state = await runtime.downloads.state(entry.model);
          ctx.ui.notify(
            `Paused ${entry.model.name} at ${formatProgress(state)}. /uzu model resume continues it.`,
            "info",
          );
        },
      }),
      form({
        name: "resume",
        description: "continue a paused download",
        refusal: ({ state }) =>
          state?.isPaused || state?.phase instanceof DownloadPhaseError
            ? undefined
            : "has no download to resume",
        act: (ctx, entry) => download(ctx, entry, "Resuming"),
      }),
      form({
        name: "delete",
        description: "remove a model's files from this device",
        refusal: ({ model, state }) =>
          !state
            ? "is a directory of yours, which Uzu does not delete"
            : runtime.downloads.isDeleting(model)
              ? "is already being deleted"
              : state.isDownloaded ||
                  state.isInProgress ||
                  state.downloadedBytes > 0
                ? undefined
                : "is not on this device",
        act: async (ctx, entry) => {
          const { name, identifier } = entry.model;
          const loaded = runtime.cache.resident === identifier;
          if (
            ctx.hasUI &&
            !(await ctx.ui.confirm(
              `Delete ${name}?`,
              `This frees ${formatBytes(entry.state?.downloadedBytes ?? 0)}.${loaded ? " The model is loaded and is unloaded first." : ""}`,
            ))
          )
            return;
          const done = runtime.delete(entry.model);
          if (!ctx.hasUI) return done;
          done.then(
            () => host.notify(`Deleted ${name}`),
            (error: unknown) =>
              host.notify(
                `Deleting ${name} failed: ${error instanceof Error ? error.message : String(error)}`,
                "error",
              ),
          );
        },
      }),
    ],
  };
}
