import { isDeepStrictEqual } from "node:util";
import {
  registerSessionResourceCleanup,
  type Provider,
} from "@earendil-works/pi-ai";
import type {
  ExtensionAPI,
  ExtensionContext,
  ExtensionUIContext,
} from "@earendil-works/pi-coding-agent";
import { Engine, EngineConfig } from "@trymirai/uzu";
import { SessionCache } from "./cache.js";
import { completeArgument, formatHelp } from "./commands.js";
import { prepareModel } from "./download.js";
import { api, discoverModels, modelDefinition, providerId } from "./models.js";
import {
  formatReport,
  formatStatus,
  parseStatsEntry,
  RequestLog,
  STATS_ENTRY_TYPE,
  type RequestStats,
} from "./stats.js";
import { createStream } from "./stream.js";

export default async function uzuExtension(pi: ExtensionAPI) {
  const config = EngineConfig.from_env()
    .withAllowOllamaUsage(false)
    .withAllowLmstudioUsage(false);
  // This provider owns local inference; Pi already owns cloud provider credentials.
  config.openaiApiKey =
    config.anthropicApiKey =
    config.geminiApiKey =
    config.xaiApiKey =
      undefined;
  config.basetenApiKey = config.openrouterApiKey = undefined;
  const engine = await Engine.create(config);
  await registerUzuProvider(pi, engine);
}

export async function registerUzuProvider(pi: ExtensionAPI, engine: Engine) {
  let ownerSessionId: string | undefined;
  const cache = new SessionCache(engine, () => ownerSessionId);
  // The engine loads its catalog once: from the registry, or from the copy it saved when offline.
  let catalog = await discoverModels(engine);
  let ui: ExtensionUIContext | undefined;
  // Speed describes the model that produced it, so it leaves with the model, and /uzu footer off
  // hides it. It is published only when it changes, because a streamed reply republishes per chunk.
  let active = false;
  let hidden = false;
  let sessionActive = false;
  let activity: string | undefined;
  let published: string | undefined;
  const bindUi = (next: ExtensionUIContext) => {
    if (ui !== next) {
      ui = next;
      published = undefined;
    }
  };
  const styleStatus = (text: string, color: "dim" | "error" = "dim") =>
    ui?.theme ? ui.theme.fg(color, text) : text;
  const report = () => {
    const latest = log.latest;
    const status = activity
      ? styleStatus(activity)
      : active && !hidden && latest
        ? styleStatus(formatStatus(latest), latest.error ? "error" : "dim")
        : undefined;
    if (status !== published) {
      published = status;
      ui?.setStatus("uzu", status);
    }
  };
  const setActivity = (message?: string) => {
    activity = message;
    report();
  };
  const log = new RequestLog(50, report, (entry) => {
    if (sessionActive) pi.appendEntry?.(STATS_ENTRY_TYPE, entry);
  });
  const restore = (ctx: ExtensionContext) => {
    const entries: RequestStats[] = [];
    for (const entry of ctx.sessionManager.getBranch?.() ?? []) {
      if (entry.type !== "custom" || entry.customType !== STATS_ENTRY_TYPE)
        continue;
      const parsed = parseStatsEntry(entry.data);
      if (parsed) entries.push(parsed);
    }
    log.replace(entries);
  };
  const stream = createStream(
    cache,
    async (id, signal) => {
      const entry = catalog.entries.get(id);
      if (!entry) return undefined;
      const info = await prepareModel(engine, entry.model, signal, setActivity);
      const definition = modelDefinition(entry.model, info, true);
      const next = { model: entry.model, info, definition };
      catalog.entries.set(id, next);
      // Pi refreshes its active model through the registry, preserving models.json overrides.
      if (!isDeepStrictEqual(definition, entry.definition))
        pi.registerProvider(provider);
      return next;
    },
    log,
    setActivity,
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
    getModels: () =>
      [...catalog.entries.values()].map((entry) => entry.definition),
    // Once the engine has a catalog it keeps it. What changes is which models are downloaded,
    // and, while the engine has no catalog, whether it can get one now.
    async refreshModels(context) {
      const next = await discoverModels(engine, context.signal);
      await context.publish({
        update: () => {
          catalog = next;
        },
      });
    },
    stream,
    streamSimple: stream,
  };
  pi.registerProvider(provider);
  pi.registerCommand("uzu", {
    description: "Uzu request speeds: stats, footer [on|off]",
    getArgumentCompletions: completeArgument,
    handler: async (args, ctx) => {
      const [command, argument, extra] = args.trim().split(/\s+/).filter(Boolean);
      if (command === "stats" && argument === undefined) {
        ctx.ui.notify(formatReport(log.history).join("\n"), "info");
      } else if (
        command === "footer" &&
        extra === undefined &&
        (argument === undefined || argument === "on" || argument === "off")
      ) {
        hidden = argument === "on" ? false : argument === "off" || !hidden;
        report();
        ctx.ui.notify(
          hidden
            ? "Uzu footer speed line hidden"
            : "Uzu footer speed line shown",
          "info",
        );
      } else {
        ctx.ui.notify(formatHelp(), "info");
      }
    },
  });
  const unregisterCleanup = registerSessionResourceCleanup((sessionId) => {
    void cache.release(sessionId);
  });
  pi.on("session_shutdown", async (event) => {
    if (event.reason === "quit" || event.reason === "reload")
      unregisterCleanup();
    sessionActive = false;
    activity = undefined;
    await cache.release();
    ownerSessionId = undefined;
    ui = undefined;
    published = undefined;
  });
  pi.on("before_provider_request", (_event, ctx) => {
    ownerSessionId = ctx.sessionManager.getSessionId();
  });
  pi.on("model_select", async (event, ctx) => {
    bindUi(ctx.ui);
    active = event.model.provider === providerId;
    if (
      event.previousModel?.provider === providerId &&
      (event.model.provider !== providerId ||
        event.model.id !== event.previousModel.id)
    )
      await cache.release();
    report();
  });
  pi.on("session_start", async (_event, ctx) => {
    sessionActive = true;
    ownerSessionId = ctx.sessionManager.getSessionId();
    bindUi(ctx.ui);
    active = ctx.model?.provider === providerId;
    restore(ctx);
    if (catalog.errors.length)
      ctx.ui.notify(
        `Some Uzu models could not be read:\n${catalog.errors.join("\n")}`,
        "warning",
      );
  });
  pi.on("session_tree", async (_event, ctx) => {
    bindUi(ctx.ui);
    active = ctx.model?.provider === providerId;
    restore(ctx);
  });
}
