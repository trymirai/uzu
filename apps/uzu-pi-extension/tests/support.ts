/** What the tests of whole sessions share: a process with an engine, and the sessions Pi runs in it. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { TestContext } from "node:test";
import {
  normalizeContext,
  type AnyModel,
  type Model as PiModel,
  type Provider,
  type RefreshModelsContext,
} from "@earendil-works/pi-ai";
import type {
  ExtensionAPI,
  ExtensionCommandContext,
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
  DownloadPhaseNotDownloaded,
  DownloadState,
  Model,
  ModelAccessibilityOnDevice,
  ModelSourceFilesystem,
  ModelSourceRegistry,
  ModelSpecializationChat,
  ReasoningEffort,
  RegistryProvider,
  type ChatSessionStream,
  type DownloaderStream,
} from "@trymirai/uzu";
import { registerUzuProvider } from "../src/index.js";
import { Runtime, type RuntimeEngine } from "../src/runtime.js";

export const GB = 1e9;
const chat = (
  id: string,
  source: ModelSourceFilesystem | ModelSourceRegistry,
) =>
  Model.external(
    id,
    "test",
    "Test",
    "uzu",
    "Uzu",
    "1",
    [new ModelSpecializationChat(false)],
    new ModelAccessibilityOnDevice(source),
  );
export const local = chat("local", new ModelSourceFilesystem("/models/local"));
export const remote = chat(
  "mirai/remote",
  new ModelSourceRegistry("0".repeat(40), RegistryProvider.HuggingFace),
);
const info = new ChatModelInfo(
  65536,
  new ChatModelCapabilities(false, true, [], true, true, false),
  ReasoningEffort.Default,
);
const reply = new ChatReply(
  ChatMessage.assistant().withText("ok"),
  new ChatReplyStats(0.5, 0.1, 100, 42.5, 10, 0, 5),
  ChatReplyFinishReason.Stop,
);
export const hello = () =>
  normalizeContext({
    messages: [{ role: "user", content: "hi", timestamp: 1 }],
  });
export const other = { provider: "other", id: "other" } as PiModel<string>;

/** Lets the work a handler started without waiting for it run to its end. */
export async function idle() {
  for (let turn = 0; turn < 10; turn++)
    await new Promise((resolve) => setImmediate(resolve));
}

/** A process: the engine and what all of its sessions share. */
export function machine() {
  const counts = { engines: 0, loads: 0, stops: 0, retired: 0, deletes: 0 };
  /** Holds back the loading of a model until it is called. */
  let loaded: Promise<void> | undefined;
  /** Holds back the start of a download until it is called. */
  let started: Promise<void> | undefined;
  /** What the engine was asked to do to downloads, in order. */
  const transfers: string[] = [];
  /** The loaded model at each deletion, which the engine would have waited for. */
  const residentAtDelete: (string | undefined)[] = [];
  const states = new Map<string, DownloadState>([
    [
      remote.identifier,
      new DownloadState(20 * GB, 0, new DownloadPhaseNotDownloaded()),
    ],
  ]);
  /** What the next download reports; ends on its own once it is used up. */
  let progress: (DownloadState | Promise<DownloadState | null>)[] = [];
  let models = [local, remote];
  const downloader = (model: Model) => ({
    get state() {
      return Promise.resolve(states.get(model.identifier)!);
    },
    async stop() {
      const state = states.get(model.identifier)!;
      if (!state.isDownloaded)
        states.set(
          model.identifier,
          new DownloadState(
            state.totalBytes,
            state.downloadedBytes,
            new DownloadPhaseNotDownloaded(),
          ),
        );
    },
    async delete() {
      counts.deletes++;
      residentAtDelete.push(runtime.cache.resident);
      states.set(
        model.identifier,
        new DownloadState(20 * GB, 0, new DownloadPhaseNotDownloaded()),
      );
    },
  });
  const engine = {
    get modelsOnDevice() {
      return Promise.resolve(models);
    },
    get downloadStates() {
      return Promise.resolve(Object.fromEntries(states));
    },
    async model(id: string) {
      return models.find((model) => model.identifier === id) ?? null;
    },
    async chatModelInfo(model: Model) {
      // The context limit is read from the model's files.
      return model.isDownloadable && !states.get(model.identifier)!.isDownloaded
        ? new ChatModelInfo(undefined, info.capabilities)
        : info;
    },
    async download(model: Model) {
      await started;
      transfers.push("start");
      const next = async () => {
        const state = (await progress.shift()) ?? null;
        if (state) states.set(model.identifier, state);
        return state;
      };
      return { next } as DownloaderStream;
    },
    downloader,
    async stopDownloads() {
      counts.stops++;
      transfers.push("stop all");
    },
    async chatInstance() {
      counts.loads++;
      await loaded;
      return {};
    },
    async chatWithInstance() {
      return {
        samplingDefaults: Promise.resolve(null),
        async reset() {},
        async replyWithStream() {
          const chunks = [new ChatSessionStreamChunkReplies([reply])];
          const next = async () => chunks.shift() ?? null;
          return {
            cancelToken: CancelToken.create(),
            next,
            async *[Symbol.asyncIterator]() {
              let chunk;
              while ((chunk = await next()) !== null) yield chunk;
            },
          } as ChatSessionStream;
        },
      };
    },
  } as unknown as RuntimeEngine;
  const runtime = new Runtime(
    async () => {
      counts.engines++;
      return engine;
    },
    () => counts.retired++,
  );
  return {
    runtime,
    counts,
    states,
    setProgress(value: typeof progress) {
      progress = value;
    },
    setModels(value: Model[]) {
      models = value;
    },
    residentAtDelete,
    transfers,
    /** Makes the next download wait before it starts, and returns what lets it start. */
    holdDownloadStart() {
      let start!: () => void;
      started = new Promise((resolve) => {
        start = resolve;
      });
      return start;
    },
    /** Makes the next load wait, and returns what lets it finish. */
    holdLoad() {
      let finish!: () => void;
      loaded = new Promise((resolve) => {
        finish = resolve;
      });
      return finish;
    },
  };
}

/** What Pi builds for one session: an extension instance and the session it is told about. */
export async function instance(
  t: TestContext,
  { runtime }: ReturnType<typeof machine>,
  sessionId = "session",
  settingsFile?: string,
) {
  type Handler = (
    event: ExtensionEvent,
    ctx: ExtensionCommandContext,
  ) => unknown;
  const handlers = new Map<string, Handler>();
  const entries: { type: "custom"; customType: string; data: unknown }[] = [];
  const notifications: string[] = [];
  const statuses: (string | undefined)[] = [];
  const answers = { select: undefined as string | undefined, confirm: true };
  const asked: string[] = [];
  let provider!: Provider;
  let registrations = 0;
  let command!: {
    description: string;
    handler: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
    getArgumentCompletions: (
      text: string,
    ) => { value: string; label: string; description?: string }[];
  };
  if (!settingsFile) {
    const directory = await mkdtemp(join(tmpdir(), "uzu-lifecycle-"));
    t.after(() => rm(directory, { recursive: true }));
    settingsFile = join(directory, "uzu.json");
  }
  registerUzuProvider(
    {
      registerProvider(value: Provider) {
        provider = value;
        registrations++;
      },
      registerCommand(_name: string, value: typeof command) {
        command = value;
      },
      appendEntry(customType: string, data: unknown) {
        entries.push({ type: "custom", customType, data });
      },
      on(event: string, handler: Handler) {
        handlers.set(event, handler);
      },
    } as unknown as ExtensionAPI,
    runtime,
    settingsFile,
  );
  const ui = {
    theme: {
      fg: (color: string, text: string) => `<${color}>${text}</${color}>`,
    },
    notify: (message: string) => notifications.push(message),
    setStatus: (key: string, text: string | undefined) => {
      if (key === "uzu") statuses.push(text);
    },
    async select(title: string, options: string[]) {
      asked.push(title);
      return options.find((option) =>
        option.startsWith(answers.select ?? "\0"),
      );
    },
    async confirm(title: string) {
      asked.push(title);
      return answers.confirm;
    },
  };
  const context = (
    model?: PiModel<string>,
    branch: readonly unknown[] = entries,
    hasUI = true,
  ) =>
    ({
      model,
      hasUI,
      sessionManager: {
        getSessionId: () => sessionId,
        getBranch: () => branch,
      },
      ui,
    }) as unknown as ExtensionCommandContext;
  let current = context();
  const emit = (event: object, ctx = current) =>
    handlers.get((event as ExtensionEvent).type)?.(
      event as ExtensionEvent,
      ctx,
    );
  let stored: { models: readonly AnyModel[] } | undefined;
  return {
    settingsFile,
    entries,
    notifications,
    statuses,
    answers,
    asked,
    context,
    emit,
    get provider() {
      return provider;
    },
    get registrations() {
      return registrations;
    },
    get status() {
      return statuses.at(-1);
    },
    /** Starts the session with the model it has selected. */
    async start(model?: PiModel<string>, reason = "startup") {
      current = context(model);
      await emit({ type: "session_start", reason });
      await idle();
    },
    async select(model: PiModel<string>, previousModel?: PiModel<string>) {
      current = context(model);
      await emit({ type: "model_select", model, previousModel });
      await idle();
    },
    shutdown: (reason: string) => emit({ type: "session_shutdown", reason }),
    get description() {
      return command.description;
    },
    run: (args: string, ctx = current) => command.handler(args, ctx),
    complete: (text: string) =>
      command.getArgumentCompletions(text).map((item) => item.value),
    /** What the session registered with Pi to complete what follows `/uzu`. */
    completions: (text: string) => command.getArgumentCompletions(text),
    /** What Pi does to learn a provider's models; the models it would save are kept for next time. */
    async refresh(allowNetwork: boolean) {
      const refresh: Pick<
        RefreshModelsContext,
        "stored" | "allowNetwork" | "signal" | "publish"
      > = {
        stored,
        allowNetwork,
        signal: new AbortController().signal,
        async publish({ persist, update }) {
          if (persist) stored = persist;
          update?.();
          return true;
        },
      };
      await provider.refreshModels!(refresh as RefreshModelsContext);
    },
    setStored(models: readonly AnyModel[]) {
      stored = { models };
    },
    get stored() {
      return stored?.models;
    },
    model: (id: string) =>
      provider.getModels().find((model) => model.id === id)!,
  };
}
