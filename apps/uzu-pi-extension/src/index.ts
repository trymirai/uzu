import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";
import {
  isModelType,
  registerSessionResourceCleanup,
  type Api,
  type Model,
  type Provider,
} from "@earendil-works/pi-ai";
import {
  getAgentDir,
  type ExtensionAPI,
  type ExtensionCommandContext,
  type ExtensionContext,
  type ExtensionUIContext,
} from "@earendil-works/pi-coding-agent";
import { DownloadPhaseError } from "@trymirai/uzu";
import { abortable } from "./abort.js";
import {
  completeArgument,
  formatHelp,
  resolveCommand,
  type Command,
} from "./commands.js";
import {
  describeWork,
  ensureDownloaded,
  formatBytes,
  type Settled,
} from "./download.js";
import { modelCommands } from "./manage.js";
import { api, isOnDisk, providerId } from "./models.js";
import { sharedRuntime, type Runtime } from "./runtime.js";
import { readSettings, writeSettings } from "./settings.js";
import {
  formatReport,
  formatStatus,
  recordedStats,
  RequestMonitor,
  STATS_ENTRY_TYPE,
} from "./stats.js";
import { createStream } from "./stream.js";

const DEFAULT_STATS_COUNT = 5;

const describeError = (error: unknown) =>
  error instanceof Error ? error.message : String(error);

/**
 * Pi calls this for every session it starts, and awaits it before it goes on, so nothing here
 * touches the engine. The engine wakes when a session selects an Uzu model or asks for the models.
 */
export default function uzuExtension(pi: ExtensionAPI) {
  registerUzuProvider(pi, sharedRuntime(), join(getAgentDir(), "uzu.json"));
}

export function registerUzuProvider(
  pi: ExtensionAPI,
  runtime: Runtime,
  settingsFile: string,
) {
  const session = {};
  /** Whether Pi has started this instance's session and not yet ended it. */
  let attached = false;
  let end = async (_replaced: boolean) => {};
  let ui: ExtensionUIContext | undefined;
  /** The session's model, when it is one of Uzu's. */
  let selected: string | undefined;
  /** The models Pi saved last time, shown until the engine has listed its own. */
  let restored: readonly Model<typeof api>[] = [];
  // Speed describes the model that produced it, so it leaves with the model, and /uzu footer off
  // hides it. It is published only when it changes, because a streamed reply republishes per chunk.
  let hidden = false;
  let loading: string | undefined;
  let published: string | undefined;
  const bindUi = (next: ExtensionUIContext) => {
    if (ui !== next) {
      ui = next;
      published = undefined;
    }
  };
  const style = (text: string, color: "dim" | "error" = "dim") =>
    ui ? ui.theme.fg(color, text) : text;
  const report = () => {
    const work = [
      ...(loading === undefined ? [] : [loading]),
      ...runtime.downloads.active.map(describeWork),
    ];
    const latest = monitor.latest;
    const status = work.length
      ? style(work.join(" • "))
      : selected !== undefined && !hidden && latest
        ? style(formatStatus(latest), latest.error ? "error" : "dim")
        : undefined;
    if (status !== published) {
      published = status;
      ui?.setStatus("uzu", status);
    }
  };
  const setLoading = (message?: string) => {
    loading = message;
    report();
  };
  /** For news that may come after the command or request it belongs to is over. */
  const notify = (
    message: string,
    kind: "info" | "warning" | "error" = "info",
  ) => {
    if (attached) ui?.notify(message, kind);
  };
  const monitor = new RequestMonitor(report, (entry) => {
    if (attached) pi.appendEntry(STATS_ENTRY_TYPE, entry);
  });
  /** The requests recorded on the branch the session is on. */
  const recorded = (ctx: ExtensionContext) =>
    recordedStats(ctx.sessionManager.getBranch());
  const reportErrors = () => {
    const unseen = (runtime.catalog?.errors ?? []).filter(
      (error) => !runtime.reported.has(error),
    );
    if (!unseen.length || !attached || !ui) return;
    for (const error of unseen) runtime.reported.add(error);
    ui.notify(
      `Some Uzu models could not be read:\n${unseen.join("\n")}`,
      "warning",
    );
  };
  /**
   * Shows Pi what the engine lists now. Pi reads a provider's models again when the provider is
   * registered again, which also brings the session's own model up to date and keeps the
   * overrides of models.json.
   */
  const publishModels = async () => {
    const catalog = await runtime.discover();
    reportErrors();
    if (attached) pi.registerProvider(provider);
    return catalog;
  };
  let listing = false;
  /**
   * The engine. Until it has listed its models Pi shows the list saved by an earlier run, and
   * only the interactive and RPC modes ask for a fresh one, so the first use of the engine does.
   */
  const engine = async () => {
    const started = await runtime.engine();
    if (!runtime.catalog && !listing) {
      listing = true;
      void publishModels()
        .catch(() => {})
        .finally(() => {
          listing = false;
        });
    }
    return started;
  };
  /**
   * Brings the loaded model in line with the session's, as far as that takes no download: the
   * weights load while the user types, and those of a model the session left are let go.
   */
  const warm = async () => {
    const id = selected;
    if (id === undefined) return runtime.cache.release();
    const model = await (await engine()).model(id);
    if (selected !== id) return;
    const state = model?.isDownloadable
      ? await runtime.downloads.state(model)
      : undefined;
    if (selected !== id) return;
    if (
      !model ||
      runtime.downloads.isDeleting(model) ||
      !isOnDisk(model, state)
    )
      return runtime.cache.release();
    await runtime.cache.preload(model, setLoading);
  };
  const select = (model: Model<Api> | undefined) => {
    const previous = selected;
    selected = model?.provider === providerId ? model.id : undefined;
    // A request reports whatever goes wrong with the model; until then there is nobody to tell.
    if (selected !== previous) void warm().catch(() => {});
  };
  const onDownloads = (settled?: Settled) => {
    report();
    if (!settled) return;
    const { model, state, error } = settled;
    void publishModels().catch(() => {});
    if (model.identifier === selected) void warm().catch(() => {});
    if (!settled.requested) return;
    if (state?.isDownloaded) notify(`Downloaded ${model.name}`);
    else if (error !== undefined)
      notify(
        `Downloading ${model.name} failed: ${describeError(error)}`,
        "error",
      );
    else if (state?.phase instanceof DownloadPhaseError)
      notify(
        `Downloading ${model.name} failed: ${state.phase.message}`,
        "error",
      );
  };
  const stream = createStream(
    runtime.cache,
    async (id, signal) => {
      const uzu = await engine();
      const model = await uzu.model(id);
      if (!model) return undefined;
      await ensureDownloaded(runtime.downloads, model, signal, (state) =>
        notify(
          `Downloading ${model.name}${state.totalBytes ? ` (${formatBytes(state.totalBytes)})` : ""}. Esc stops it. /uzu model download fetches a model ahead of its first use.`,
        ),
      );
      signal?.throwIfAborted();
      const info = await uzu.chatModelInfo(model);
      if (!info) throw new Error(`Unsupported Uzu chat model: ${model.name}`);
      return { model, info };
    },
    monitor,
    setLoading,
  );
  const provider: Provider<typeof api> = {
    id: providerId,
    name: "Uzu",
    auth: {
      apiKey: {
        name: "On-device Uzu",
        async resolve() {
          return { auth: {}, source: "On-device Uzu" };
        },
      },
    },
    getModels: () => runtime.catalog?.definitions ?? restored,
    async refreshModels(context) {
      if (!runtime.catalog) {
        // The engine asks its registry before it lists anything, and Pi waits for this when it
        // starts. So until the engine has listed its models in this process, the list Pi saved
        // last time stands in, and the engine is asked only where Pi allows the network.
        const stored = (context.stored?.models ?? []).filter(
          (model): model is Model<typeof api> =>
            isModelType(model, "chat") &&
            model.api === api &&
            model.provider === providerId,
        );
        if (stored.length) {
          const shown = await context.publish({
            update: () => {
              restored = stored;
            },
          });
          if (!shown || !context.allowNetwork || context.signal.aborted) return;
        }
      }
      const catalog = await abortable(runtime.discover(), context.signal);
      reportErrors();
      if (!isDeepStrictEqual(context.stored?.models, catalog.definitions))
        await context.publish({ persist: { models: catalog.definitions } });
    },
    stream,
    streamSimple: stream,
  };
  pi.registerProvider(provider);

  const setFooter = async (ctx: ExtensionCommandContext, visible: boolean) => {
    hidden = !visible;
    report();
    const outcome = `Uzu footer speed line ${visible ? "shown" : "hidden"}`;
    try {
      await writeSettings(settingsFile, { footer: visible });
      ctx.ui.notify(outcome, "info");
    } catch (error) {
      ctx.ui.notify(
        `${outcome} for this session only: ${settingsFile} could not be saved (${describeError(error)})`,
        "warning",
      );
    }
  };
  const commands: Command<ExtensionCommandContext>[] = [
    {
      name: "stats",
      description: `show the speeds of the latest requests, ${DEFAULT_STATS_COUNT} unless a count is given`,
      argument: { name: "count", values: () => [] },
      run: (ctx, argument = `${DEFAULT_STATS_COUNT}`) => {
        if (!/^[1-9]\d*$/.test(argument))
          throw new Error(`"${argument}" is not a number of requests to show`);
        ctx.ui.notify(
          formatReport(recorded(ctx), Number(argument)).join("\n"),
          "info",
        );
      },
    },
    modelCommands({
      runtime,
      list: async () => [...(await publishModels()).entries.values()],
      ids: () => provider.getModels().map((model) => model.id),
      selected: () => selected,
      notify,
    }),
    {
      name: "footer",
      description: "show or hide the speed line in the footer",
      run: (ctx) => setFooter(ctx, hidden),
      children: [
        {
          name: "on",
          description: "show the speed line in the footer",
          run: (ctx) => setFooter(ctx, true),
        },
        {
          name: "off",
          description: "hide the speed line in the footer",
          run: (ctx) => setFooter(ctx, false),
        },
      ],
    },
  ];
  pi.registerCommand("uzu", {
    // The name is only where the forms live; what it does is what they do.
    description: `Uzu commands: ${commands.map(({ name }) => name).join(", ")}`,
    getArgumentCompletions: (text) => completeArgument(commands, text),
    handler: async (args, ctx) => {
      const command = resolveCommand(commands, args);
      if (!command) return ctx.ui.notify(formatHelp(commands, "/uzu"), "info");
      try {
        await command.run(ctx, command.argument);
      } catch (error) {
        // Without a user interface the notification goes nowhere, and the run must fail instead.
        if (!ctx.hasUI) throw error;
        ctx.ui.notify(describeError(error), "error");
      }
    },
  });

  pi.on("session_start", async (_event, ctx) => {
    attached = true;
    const inherits = runtime.attach(session);
    const sessionId = ctx.sessionManager.getSessionId();
    const unsubscribe = runtime.downloads.subscribe(onDownloads);
    // Pi announces the end of a session with session_shutdown. A host that only disposes of the
    // session is noticed here.
    const unregister = registerSessionResourceCleanup((disposed) => {
      if (disposed === sessionId) void end(false);
    });
    end = async (replaced) => {
      if (!attached) return;
      attached = false;
      unregister();
      unsubscribe();
      // Whatever was still deciding what to load for this session has nothing to load for.
      selected = undefined;
      loading = undefined;
      ui = undefined;
      published = undefined;
      await runtime.detach(session, replaced);
    };
    bindUi(ctx.ui);
    try {
      hidden = !(await readSettings(settingsFile)).footer;
    } catch (error) {
      ctx.ui.notify(
        `Ignoring ${settingsFile}: ${describeError(error)}`,
        "warning",
      );
    }
    monitor.show(recorded(ctx).at(-1));
    reportErrors();
    select(ctx.model);
    // A session that inherits a loaded model it does not use lets it go.
    if (selected === undefined && inherits) void runtime.cache.release();
  });
  pi.on("session_shutdown", (event) =>
    // The session Pi starts in place of this one finds the model loaded and downloads running.
    end(
      event.reason === "new" ||
        event.reason === "resume" ||
        event.reason === "fork",
    ),
  );
  pi.on("model_select", (event, ctx) => {
    bindUi(ctx.ui);
    select(event.model);
    report();
  });
  pi.on("session_tree", (_event, ctx) => {
    bindUi(ctx.ui);
    select(ctx.model);
    monitor.show(recorded(ctx).at(-1));
  });
}
