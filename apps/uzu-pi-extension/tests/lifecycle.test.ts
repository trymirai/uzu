import assert from "node:assert/strict";
import { test } from "node:test";
import {
  cleanupSessionResources,
  getSupportedThinkingLevels,
  normalizeContext,
  type Model as PiModel,
  type Provider,
} from "@earendil-works/pi-ai";
import type {
  ExtensionAPI,
  ExtensionContext,
  ExtensionEvent,
} from "@earendil-works/pi-coding-agent";
import {
  CancelToken,
  ChatMessage,
  ChatModelCapabilities,
  ChatModelInfo,
  ChatReply,
  ChatReplyFinishReason,
  ChatReplyStats,
  ChatSessionStreamChunkReplies,
  Model,
  ModelAccessibilityOnDevice,
  ModelSourceFilesystem,
  ModelSpecializationChat,
  ReasoningEffort,
  type ChatSessionStream,
  type ChatSessionStreamChunk,
  type Engine,
} from "@trymirai/uzu";
import { SessionCache } from "../src/cache.js";
import { formatHelp } from "../src/commands.js";
import { registerUzuProvider } from "../src/index.js";
import { STATS_ENTRY_TYPE } from "../src/stats.js";

const model = Model.external(
  "test",
  "local",
  "Local",
  "uzu",
  "Uzu",
  "1",
  [new ModelSpecializationChat(false)],
  new ModelAccessibilityOnDevice(new ModelSourceFilesystem("/test/model")),
);
const info = new ChatModelInfo(
  65536,
  new ChatModelCapabilities(false, true, [], true, true, false),
  ReasoningEffort.Default,
);

function fixture(replyChunks?: ChatSessionStreamChunk[]) {
  type Handler = (event: ExtensionEvent, ctx: ExtensionContext) => unknown;
  type Command = {
    description: string;
    handler: (args: string, ctx: ExtensionContext) => unknown;
  };
  const handlers = new Map<string, Handler>();
  const commands = new Map<string, Command>();
  const entries: { type: "custom"; customType: string; data: unknown }[] = [];
  let provider: Provider;
  let loads = 0;
  const pi = {
    registerProvider(value: Provider) {
      provider = value;
    },
    registerCommand(name: string, command: Command) {
      commands.set(name, command);
    },
    appendEntry(customType: string, data: unknown) {
      entries.push({ type: "custom", customType, data });
    },
    on(event: string, handler: Handler) {
      handlers.set(event, handler);
      return () => handlers.delete(event);
    },
  } as unknown as ExtensionAPI;
  const engine = {
    modelsOnDevice: Promise.resolve([model]),
    downloadStates: Promise.resolve({}),
    async chatModelInfo() {
      return info;
    },
    async chatInstance() {
      loads++;
      return {};
    },
    async chatWithInstance() {
      if (!replyChunks) throw new Error("Stop before inference");
      return {
        async reset() {},
        async replyWithStream() {
          let index = 0;
          const next = async () => replyChunks[index++] ?? null;
          return {
            cancelToken: CancelToken.create(),
            next,
            [Symbol.asyncIterator]() {
              return {
                async next() {
                  const value = await next();
                  return value === null
                    ? { done: true as const, value: undefined }
                    : { done: false as const, value };
                },
              };
            },
          } as unknown as ChatSessionStream;
        },
      };
    },
  } as unknown as Engine;
  const context = (
    sessionId = "session",
    model?: PiModel<string>,
    branch: readonly unknown[] = entries,
  ) => {
    const statuses = new Map<string, string | undefined>();
    const statusHistory: (string | undefined)[] = [];
    const notifications: string[] = [];
    const ctx = {
      model,
      sessionManager: {
        getSessionId: () => sessionId,
        getBranch: () => branch,
      },
      ui: {
        theme: {
          fg: (color: string, text: string) => `<${color}>${text}</${color}>`,
        },
        notify: (message: string) => notifications.push(message),
        setStatus: (key: string, text: string | undefined) => {
          statuses.set(key, text);
          if (key === "uzu") statusHistory.push(text);
        },
      },
    } as unknown as ExtensionContext;
    return { ctx, statuses, statusHistory, notifications };
  };
  const run = async (event: ExtensionEvent, ctx: ExtensionContext) =>
    handlers.get(event.type)?.(event, ctx);
  return {
    pi,
    engine,
    commands,
    entries,
    context,
    run,
    get provider() {
      return provider;
    },
    get loads() {
      return loads;
    },
    async emit(event: ExtensionEvent, sessionId = "session") {
      await run(event, context(sessionId).ctx);
    },
  };
}

test("the engine's models register, and Pi's refresh reads them again with or without a network", async (t) => {
  const f = fixture();
  await registerUzuProvider(f.pi, f.engine);
  t.after(() => f.emit({ type: "session_shutdown", reason: "quit" }));
  assert.equal(f.provider.getModels().length, 1);
  assert.equal(f.provider.getModels()[0]?.name, model.name);

  for (const allowNetwork of [false, true]) {
    let publications = 0;
    await f.provider.refreshModels!({
      allowNetwork,
      signal: new AbortController().signal,
      publish: async ({ update }) => {
        update?.();
        publications++;
        return true;
      },
    });
    assert.equal(publications, 1);
    assert.equal(f.provider.getModels().length, 1);
  }
});

test("provider cleanup uses the Pi session even before session_start", async (t) => {
  const f = fixture();
  await registerUzuProvider(f.pi, f.engine);
  t.after(() => f.emit({ type: "session_shutdown", reason: "quit" }));
  const definition = f.provider.getModels()[0]!;
  const context = normalizeContext({
    messages: [{ role: "user", content: "hello", timestamp: 1 }],
  });
  for (const owner of ["first", "second"]) {
    const response = await f.provider.streamSimple(definition, context, {
      sessionId: "temporary-summary-id",
      cacheRetention: "none",
      onPayload: async (payload) => {
        await f.emit({ type: "before_provider_request", payload }, owner);
      },
    }).result();
    assert.equal(response.errorMessage, "Stop before inference");
    cleanupSessionResources(owner);
  }
  assert.equal(f.loads, 2);
});

test("capability changes refresh Pi's model even when its name and context stay the same", async (t) => {
  const f = fixture();
  const registration = t.mock.method(f.pi, "registerProvider");
  await registerUzuProvider(f.pi, f.engine);
  t.after(() => f.emit({ type: "session_shutdown", reason: "quit" }));
  const definition = f.provider.getModels()[0]!;
  assert.deepEqual(getSupportedThinkingLevels(definition), ["off"]);
  t.mock.method(f.engine, "chatModelInfo", async () => new ChatModelInfo(
    info.contextLength,
    new ChatModelCapabilities(true, true, [ReasoningEffort.Disabled, ReasoningEffort.Default], true, true, false),
    ReasoningEffort.Default,
  ));
  await f.provider.streamSimple(definition, normalizeContext({
    messages: [{ role: "user", content: "hello", timestamp: 1 }],
  })).result();
  assert.equal(registration.mock.callCount(), 2);
  const refreshed = f.provider.getModels()[0]!;
  assert.equal(refreshed.name, definition.name);
  assert.equal(refreshed.contextWindow, definition.contextWindow);
  assert.deepEqual(getSupportedThinkingLevels(refreshed), ["off", "medium"]);
});

test("session cleanup survives replacements and unregisters on quit or reload", async (t) => {
  const releases: (string | undefined)[] = [];
  t.mock.method(SessionCache.prototype, "release", async (sessionId?: string) => {
    releases.push(sessionId);
  });
  for (const finalReason of ["quit", "reload"] as const) {
    const f = fixture();
    await registerUzuProvider(f.pi, f.engine);
    try {
      await f.emit({ type: "session_start", reason: "startup" });
      for (const reason of ["new", "resume", "fork"] as const) {
        releases.length = 0;
        await f.emit({ type: "session_shutdown", reason });
        cleanupSessionResources("old");
        await f.emit({ type: "session_start", reason }, "next");
        cleanupSessionResources("next");
        assert.deepEqual(releases, [undefined, "old", "next"]);
      }
      await f.emit({ type: "session_shutdown", reason: finalReason });
      releases.length = 0;
      cleanupSessionResources("disposed");
      assert.deepEqual(releases, []);
    } finally {
      await f.emit({ type: "session_shutdown", reason: "quit" });
    }
  }
});

test("/uzu drives the speed report, persists in session, and follows the active model", async (t) => {
  const reply = new ChatReply(
    ChatMessage.assistant().withText("ok"),
    new ChatReplyStats(0.5, 0.1, 100, 42.5, 10, 0, 5),
    ChatReplyFinishReason.Stop,
  );
  const f = fixture([new ChatSessionStreamChunkReplies([reply])]);
  await registerUzuProvider(f.pi, f.engine);
  t.after(() => f.emit({ type: "session_shutdown", reason: "quit" }));
  const command = f.commands.get("uzu");
  assert.ok(command?.description);
  const definition = f.provider.getModels()[0]!;
  const { ctx, statuses, statusHistory, notifications } = f.context(
    "session",
    definition,
  );
  await f.run({ type: "session_start", reason: "startup" }, ctx);
  assert.equal(statuses.get("uzu"), undefined);
  await command.handler("stats", ctx);
  assert.deepEqual(notifications, ["No Uzu requests yet."]);
  await f.provider.stream!(
    definition,
    normalizeContext({
      messages: [{ role: "user", content: "hi", timestamp: 1 }],
    }),
    { sessionId: "session" },
  ).result();
  const status = statuses.get("uzu");
  assert.equal(status, "<dim>42.5 t/s • 100.0 t/s prefill • ttft 0.10s</dim>");
  assert.deepEqual(statusHistory, [
    `<dim>Loading ${model.name}</dim>`,
    undefined,
    status,
  ]);
  assert.equal(f.entries.length, 1);
  assert.equal(f.entries[0]?.customType, STATS_ENTRY_TYPE);
  await command.handler("stats", ctx);
  assert.ok(notifications.at(-1)?.includes("42.5 t/s"));
  // Reload restores recorded stats from the branch; /tree switching branches updates both UI and /uzu stats.
  await f.emit({ type: "session_shutdown", reason: "reload" });
  await f.run({ type: "session_start", reason: "reload" }, ctx);
  assert.equal(statuses.get("uzu"), status);
  assert.equal(f.entries.length, 1);
  const emptyBranch = f.context("session", definition, []);
  await f.run(
    { type: "session_tree" } as unknown as ExtensionEvent,
    emptyBranch.ctx,
  );
  assert.equal(emptyBranch.statuses.get("uzu"), undefined);
  await command.handler("stats", emptyBranch.ctx);
  assert.equal(emptyBranch.notifications.at(-1), "No Uzu requests yet.");
  await f.run({ type: "session_tree" } as unknown as ExtensionEvent, ctx);
  assert.equal(statuses.get("uzu"), status);
  // Footer toggle + explicit on/off.
  await command.handler("footer", ctx);
  assert.equal(statuses.get("uzu"), undefined);
  assert.equal(notifications.at(-1), "Uzu footer speed line hidden");
  await command.handler("footer off", ctx);
  assert.equal(statuses.get("uzu"), undefined);
  await command.handler("footer on", ctx);
  assert.equal(statuses.get("uzu"), status);
  assert.equal(notifications.at(-1), "Uzu footer speed line shown");
  // Switching away from Uzu hides the footer; switching back restores it.
  const other = { provider: "other", id: "other" } as unknown as PiModel<string>;
  await f.run(
    {
      type: "model_select",
      model: other,
      previousModel: definition,
    } as unknown as ExtensionEvent,
    ctx,
  );
  assert.equal(statuses.get("uzu"), undefined);
  await f.run(
    {
      type: "model_select",
      model: definition,
      previousModel: other,
    } as unknown as ExtensionEvent,
    ctx,
  );
  assert.equal(statuses.get("uzu"), status);
  // Unknown forms and trailing arguments show help.
  for (const invalid of ["", "nonsense", "stats extra", "footer on extra"]) {
    await command.handler(invalid, ctx);
    assert.equal(notifications.at(-1), formatHelp(), invalid);
  }
});
