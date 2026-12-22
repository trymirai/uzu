import assert from "node:assert/strict";
import { test } from "node:test";
import {
  clampThinkingLevel,
  createAssistantMessageEventStream,
  getSupportedThinkingLevels,
  isContextOverflow,
  normalizeContext,
  type AssistantMessage,
  type AssistantMessageEvent,
  type ImageContent,
  type ModelThinkingLevel,
  type SimpleStreamOptions,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
  CancelToken,
  ChatConfig,
  ChatContentBlockImage,
  ChatContentBlockText,
  ChatContentBlockToolCallCandidate,
  ChatContentBlockToolCallResult,
  ChatMessage,
  ChatModelCapabilities,
  ChatModelInfo,
  ChatReply,
  ChatReplyFinishReason,
  ChatReplyStats,
  ChatReplyConfig,
  ChatRoleDeveloper,
  ChatRoleSystem,
  ChatRoleUser,
  ChatSessionState,
  ChatSessionStreamChunkError,
  ChatSessionStreamChunkReplies,
  ContextLengthMaximal,
  DownloadPhaseDownloaded,
  DownloadPhaseNotDownloaded,
  DownloadState,
  Metadata,
  Model,
  ModelAccessibilityOnDevice,
  ModelProperties,
  ModelSourceFilesystem,
  ModelSourceRegistry,
  ModelSpecializationChat,
  ReasoningEffort,
  RegistryProvider,
  SamplingMethodStochastic,
  SamplingParameters,
  SamplingPolicyCustom,
  ToolCall,
  ToolDescriptionFunction,
  Value,
  type ChatInstance,
  type ChatSession,
  type ChatSessionStream,
  type ChatSessionStreamChunk,
} from "@trymirai/uzu";
import { SessionCache } from "../src/cache.js";
import { nativeMessage, prepareInput } from "../src/messages.js";
import { discoverModels, modelDefinition } from "../src/models.js";
import { RequestMonitor, type RequestStats } from "../src/stats.js";
import { createStream, emptyMessage } from "../src/stream.js";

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
  new ChatModelCapabilities(
    true,
    true,
    [ReasoningEffort.Default, ReasoningEffort.Disabled],
    true,
    true,
    false,
  ),
  ReasoningEffort.Default,
);
const definition = modelDefinition(model, info);
const schema = (properties: Record<string, "string" | "integer">) => ({
  type: "object",
  properties: Object.fromEntries(
    Object.entries(properties).map(([name, type]) => [name, { type }]),
  ),
  required: Object.keys(properties),
});
const context = (): TranscriptContext =>
  normalizeContext({
    systemPrompt: "Help",
    tools: [
      {
        name: "read",
        description: "Read",
        parameters: schema({ path: "string" }),
      },
    ],
    messages: [{ role: "user", content: "hello", timestamp: 1 }],
  });
const reply = (message: ChatMessage, finish?: ChatReplyFinishReason) =>
  new ChatReply(
    message,
    new ChatReplyStats(1, undefined, undefined, undefined, 8, 32, 5),
    finish,
  );
const candidate = (id: string, raw: string) =>
  new ChatContentBlockToolCallCandidate(new Value(JSON.stringify(raw)), id);
const call = (id: string, name: string, args: unknown) =>
  new ToolCall(id, name, new Value(JSON.stringify(args)));

async function collect(
  stream: ReturnType<typeof createAssistantMessageEventStream>,
) {
  const events: AssistantMessageEvent[] = [];
  for await (const event of stream) events.push(structuredClone(event));
  return { events, message: await stream.result() };
}

function fixture(monitor?: RequestMonitor) {
  let resolutions = 0;
  let loads = 0;
  let resets = 0;
  let sessions = 0;
  const inputs: ChatMessage[][] = [];
  const instanceConfigs: ChatConfig[] = [];
  const replyConfigs: ChatReplyConfig[] = [];
  let chunks: ChatSessionStreamChunk[] = [];
  let onNext: (() => Promise<void>) | undefined;
  let token: CancelToken;
  let samplingDefaults: SamplingParameters | null = null;
  const engine = {
    async chatInstance(
      _model: Model,
      config: ChatConfig,
    ): Promise<ChatInstance> {
      instanceConfigs.push(config);
      loads++;
      return { model };
    },
    async chatWithInstance(): Promise<ChatSession> {
      sessions++;
      return {
        state: Promise.resolve(ChatSessionState.Idle),
        messages: Promise.resolve([]),
        supportsToolCalls: Promise.resolve(true),
        samplingDefaults: Promise.resolve(samplingDefaults),
        async addTool() {
          return undefined;
        },
        async addTools() {
          return undefined;
        },
        async reset() {
          resets++;
        },
        async reply() {
          throw new Error("unused");
        },
        async replyWithStream(messages, config): Promise<ChatSessionStream> {
          replyConfigs.push(config);
          inputs.push(messages);
          token = CancelToken.create();
          const next = async () => {
            await new Promise<void>((resolve) => setImmediate(resolve));
            await onNext?.();
            return token.isCancelled ? null : (chunks.shift() ?? null);
          };
          return {
            cancelToken: token,
            next,
            async *[Symbol.asyncIterator]() {
              let chunk;
              while ((chunk = await next()) !== null) yield chunk;
            },
          };
        },
      };
    },
  };
  const cache = new SessionCache(async () => engine);
  const stream = createStream(
    cache,
    async () => {
      resolutions++;
      return { model, info };
    },
    monitor,
  );
  return {
    cache,
    stream,
    inputs,
    instanceConfigs,
    replyConfigs,
    get resolutions() {
      return resolutions;
    },
    get loads() {
      return loads;
    },
    get resets() {
      return resets;
    },
    get sessions() {
      return sessions;
    },
    setReplies(replies: ChatReply[]) {
      chunks = replies.map(
        (value) => new ChatSessionStreamChunkReplies([value]),
      );
    },
    setChunks(value: ChatSessionStreamChunk[]) {
      chunks = value;
    },
    setOnNext(callback: () => Promise<void>) {
      onNext = callback;
    },
    setSamplingDefaults(value: SamplingParameters) {
      samplingDefaults = value;
    },
    get token() {
      return token;
    },
  };
}

test("streams reasoning, Unicode text and tool arguments as Pi events, each block ending when the next begins", async () => {
  const f = fixture();
  f.setReplies([
    reply(ChatMessage.assistant().withReasoning("think")),
    reply(ChatMessage.assistant().withReasoning("thinking").withText("🙂")),
    reply(
      ChatMessage.assistant()
        .withReasoning("thinking")
        .withText("🙂 ok")
        .withBlock(candidate("id", "<function=read>\n<parameter=path>\n/")),
    ),
    reply(
      ChatMessage.assistant()
        .withReasoning("thinking")
        .withText("🙂 ok")
        .withToolCall(call("id", "read", { path: "/tmp" })),
      ChatReplyFinishReason.ToolCalls,
    ),
  ]);
  const result = await collect(
    f.stream(definition, context(), { sessionId: "s" }),
  );
  assert.equal(result.message.stopReason, "toolUse");
  assert.deepEqual(
    result.events.map((event) => event.type),
    [
      "start",
      "thinking_start",
      "thinking_delta",
      "thinking_delta",
      "thinking_end",
      "text_start",
      "text_delta",
      "text_delta",
      "text_end",
      "toolcall_start",
      "toolcall_delta",
      "toolcall_delta",
      "toolcall_end",
      "done",
    ],
  );
  assert.deepEqual(result.message.content, [
    { type: "thinking", thinking: "thinking" },
    { type: "text", text: "🙂 ok" },
    { type: "toolCall", id: "id", name: "read", arguments: { path: "/tmp" } },
  ]);
  const deltas = result.events.filter((e) => e.type === "toolcall_delta");
  assert.deepEqual(
    deltas.map((e) => e.delta),
    ['{"path":"/', 'tmp"}'],
  );
  // While a call streams, its arguments are what has been written of them so far.
  assert.deepEqual(deltas[0]!.partial.content[2], {
    type: "toolCall",
    id: "id",
    name: "read",
    arguments: { path: "/" },
  });
  assert.deepEqual(result.message.usage, {
    input: 8,
    cacheRead: 32,
    output: 5,
    cacheWrite: 0,
    totalTokens: 45,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  });
});

test("text the model writes after a tool call starts a block of its own", async () => {
  const f = fixture();
  f.setReplies([
    reply(ChatMessage.assistant().withText("first")),
    reply(
      ChatMessage.assistant()
        .withText("first")
        .withToolCall(call("id", "read", { path: "a" })),
    ),
    reply(
      ChatMessage.assistant()
        .withText("first, then more")
        .withToolCall(call("id", "read", { path: "a" })),
      ChatReplyFinishReason.ToolCalls,
    ),
  ]);
  const { message } = await collect(f.stream(definition, context()));
  assert.deepEqual(message.content, [
    { type: "text", text: "first" },
    { type: "toolCall", id: "id", name: "read", arguments: { path: "a" } },
    { type: "text", text: ", then more" },
  ]);
});

test("tool declarations use the developer role while instructions and reasoning stay in system", async () => {
  const f = fixture();
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f.stream(definition, context(), { sessionId: "s" }).result();
  const messages = f.inputs[0]!;
  assert.equal(messages.length, 3);
  assert.ok(messages[0]!.role instanceof ChatRoleSystem);
  assert.equal(messages[0]!.text, "Help");
  assert.equal(messages[0]!.reasoningEffort, ReasoningEffort.Disabled);
  assert.deepEqual(messages[0]!.toolNamespaces, []);
  assert.ok(messages[1]!.role instanceof ChatRoleDeveloper);
  assert.equal(messages[1]!.toolNamespaces[0]!.name, "functions");
  const tool = messages[1]!.toolNamespaces[0]!.tools[0]!;
  assert.ok(tool instanceof ToolDescriptionFunction);
  assert.equal(tool.toolFunction.name, "read");
  const parameters = tool.toolFunction.parameters;
  assert.ok(parameters);
  assert.deepEqual(JSON.parse(parameters.json), {
    type: "object",
    properties: { path: { type: "string" } },
    required: ["path"],
  });
  assert.ok(messages[2]!.role instanceof ChatRoleUser);

  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f
    .stream(definition, context(), { sessionId: "s", toolChoice: "none" })
    .result();
  assert.equal(f.resets, 1);
  assert.equal(f.inputs[1]!.length, 2);
  assert.ok(f.inputs[1]![0]!.role instanceof ChatRoleSystem);
  assert.ok(f.inputs[1]![1]!.role instanceof ChatRoleUser);
  assert.deepEqual(
    f.inputs[1]!.flatMap((message) => message.toolNamespaces),
    [],
  );
});

test("tool round trips append only results, keep weights and KV, and reset on history or settings changes", async () => {
  const f = fixture();
  const firstContext = context();
  f.setReplies([
    reply(
      ChatMessage.assistant().withToolCall(call("id", "read", { path: "a" })),
      ChatReplyFinishReason.ToolCalls,
    ),
  ]);
  const first = await f
    .stream(definition, firstContext, { sessionId: "s" })
    .result();
  const next = normalizeContext({
    messages: [
      ...firstContext.messages,
      first,
      {
        role: "toolResult",
        toolCallId: "id",
        toolName: "read",
        content: [{ type: "text", text: "file" }],
        isError: false,
        timestamp: 2,
      },
    ],
  });
  f.setReplies([
    reply(ChatMessage.assistant().withText("done"), ChatReplyFinishReason.Stop),
  ]);
  const second = await f.stream(definition, next, { sessionId: "s" }).result();
  assert.equal(second.stopReason, "stop");
  assert.equal(f.inputs[0]?.length, 3);
  assert.equal(f.inputs[1]?.length, 1);
  assert.equal(
    f.inputs[1]?.[0]?.content[0]?.constructor.name,
    "ChatContentBlockToolCallResult",
  );
  assert.equal(f.loads, 1);
  assert.equal(f.resets, 0);
  f.setReplies([
    reply(
      ChatMessage.assistant().withText("branch"),
      ChatReplyFinishReason.Stop,
    ),
  ]);
  await f.stream(definition, firstContext, { sessionId: "s" }).result();
  assert.equal(f.resets, 1);
  f.setReplies([
    reply(
      ChatMessage.assistant().withText("reason"),
      ChatReplyFinishReason.Stop,
    ),
  ]);
  await f
    .stream(definition, firstContext, { sessionId: "s", reasoning: "low" })
    .result();
  assert.equal(f.resets, 2);
  assert.equal(f.loads, 1);
  await f.cache.release();
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f.stream(definition, firstContext, { sessionId: "other" }).result();
  assert.equal(f.loads, 2);
});

test("a different session, changed tools and cacheRetention none never reuse prior KV state", async () => {
  const f = fixture();
  for (const sessionId of ["one", "two", "two"]) {
    f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
    const input = context();
    if (f.inputs.length === 2)
      input.messages.unshift({
        role: "system",
        content: "changed",
        timestamp: 2,
      });
    await f.stream(definition, input, { sessionId }).result();
  }
  assert.equal(f.resets, 2);
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f
    .stream(definition, context(), { sessionId: "two", cacheRetention: "none" })
    .result();
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f.stream(definition, context(), { sessionId: "two" }).result();
  assert.equal(f.sessions, 2);
  assert.equal(f.loads, 1);
});

test("unidentified, unterminated and overflowing streams fail instead of executing partial calls", async () => {
  for (const value of [
    reply(
      ChatMessage.assistant().withBlock(
        new ChatContentBlockToolCallCandidate(new Value('"unfinished"')),
      ),
      ChatReplyFinishReason.ToolCalls,
    ),
    // The model began a call the engine could not even name.
    reply(
      ChatMessage.assistant().withBlock(candidate("id", "garbage")),
      ChatReplyFinishReason.ToolCalls,
    ),
    reply(ChatMessage.assistant().withText("unfinished")),
    reply(ChatMessage.assistant(), ChatReplyFinishReason.ContextLimitReached),
    reply(
      ChatMessage.assistant().withToolCall(
        call("id", "read", { __uzu_unparsed_arguments: "partial" }),
      ),
      ChatReplyFinishReason.ContextLimitReached,
    ),
  ]) {
    const f = fixture();
    f.setReplies([value]);
    const { events, message } = await collect(
      f.stream(definition, context(), { sessionId: "s" }),
    );
    assert.equal(message.stopReason, "error");
    assert.equal(events.filter((e) => e.type === "error").length, 1);
    assert.equal(
      events.filter((e) => e.type === "done" || e.type === "toolcall_end")
        .length,
      0,
    );
    if (value.finishReason === ChatReplyFinishReason.ContextLimitReached)
      assert.match(message.errorMessage!, /context_length_exceeded/);
    f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
    await f.stream(definition, context(), { sessionId: "s" }).result();
    assert.equal(f.sessions, 2);
  }
});

test("a tool call the model got wrong goes back to it instead of failing the turn", async () => {
  const unparsed = fixture();
  unparsed.setReplies([
    reply(
      ChatMessage.assistant()
        .withToolCall(
          call("bad", "read", { __uzu_unparsed_arguments: "{oops" }),
        )
        .withToolCall(call("good", "read", { path: "a" })),
      ChatReplyFinishReason.ToolCalls,
    ),
  ]);
  const first = await collect(
    unparsed.stream(definition, context(), { sessionId: "s" }),
  );
  assert.equal(first.message.stopReason, "toolUse");
  assert.deepEqual(first.message.content, [
    {
      type: "toolCall",
      id: "bad",
      name: "read",
      arguments: {},
      argumentsError:
        "Tool arguments must be a JSON object\n\nReceived arguments:\n{oops",
    },
    { type: "toolCall", id: "good", name: "read", arguments: { path: "a" } },
  ]);
  assert.equal(
    first.events.filter((event) => event.type === "toolcall_end").length,
    2,
  );
  // The engine holds a finished call, so the conversation goes on from where it is.
  unparsed.setReplies([
    reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop),
  ]);
  await unparsed
    .stream(
      definition,
      normalizeContext({
        messages: [
          ...context().messages,
          first.message,
          ...["bad", "good"].map((toolCallId) => ({
            role: "toolResult" as const,
            toolCallId,
            toolName: "read",
            content: [{ type: "text" as const, text: "result" }],
            isError: toolCallId === "bad",
            timestamp: 2,
          })),
        ],
      }),
      { sessionId: "s" },
    )
    .result();
  assert.equal(unparsed.sessions, 1);
  assert.equal(unparsed.inputs[1]?.length, 2);

  for (const finish of [
    ChatReplyFinishReason.ToolCalls,
    ChatReplyFinishReason.Length,
  ]) {
    const raw = "<function=read>\n<parameter=path>\n/tm";
    const unfinished = fixture();
    unfinished.setReplies([
      reply(ChatMessage.assistant().withBlock(candidate("id", raw)), finish),
    ]);
    const { message, events } = await collect(
      unfinished.stream(definition, context(), { sessionId: "s" }),
    );
    assert.equal(
      message.stopReason,
      finish === ChatReplyFinishReason.Length ? "length" : "toolUse",
    );
    assert.deepEqual(message.content, [
      {
        type: "toolCall",
        id: "id",
        name: "read",
        arguments: {},
        argumentsError: `The tool call was not completed\n\nReceived arguments:\n${raw}`,
      },
    ]);
    assert.equal(events.at(-2)?.type, "toolcall_end");
    // The engine cannot continue from inside a call, so the next request starts it afresh.
    unfinished.setReplies([
      reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop),
    ]);
    await unfinished.stream(definition, context(), { sessionId: "s" }).result();
    assert.equal(unfinished.sessions, 2);
  }

  // A reply that ran out of tokens before its call had a name is just a short reply.
  const cut = fixture();
  cut.setReplies([
    reply(
      ChatMessage.assistant()
        .withText("I will")
        .withBlock(candidate("id", "<fun")),
      ChatReplyFinishReason.Length,
    ),
  ]);
  const short = await cut.stream(definition, context()).result();
  assert.equal(short.stopReason, "length");
  assert.deepEqual(short.content, [{ type: "text", text: "I will" }]);
});

test("native input overflow triggers Pi's compaction detector without relabeling other errors", async () => {
  for (const error of [
    { type: "Backend", error: { type: "ContextOverflow" } },
    { type: "Backend", error: { type: "Other", message: "Context overflow" } },
    {
      type: "Backend",
      error: { type: "Backend", message: "Unable to allocate buffer" },
    },
    { type: "Loading", message: "Context overflow" },
  ] as const) {
    const f = fixture();
    f.setChunks([new ChatSessionStreamChunkError(error)]);
    const { message, events } = await collect(
      f.stream(definition, context(), { sessionId: "s" }),
    );
    const overflow =
      error.type === "Backend" && error.error.type === "ContextOverflow";
    assert.equal(message.stopReason, "error");
    assert.equal(isContextOverflow(message), overflow);
    if (!overflow) assert.equal(message.errorMessage, JSON.stringify(error));
    assert.equal(events.filter((event) => event.type === "error").length, 1);
    f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
    await f.stream(definition, context(), { sessionId: "s" }).result();
    assert.equal(f.sessions, 2);
  }
});

test("unsupported required tool constraints fail before download or inference", async () => {
  for (const choice of ["any", { type: "tool", name: "read" }]) {
    const f = fixture();
    f.setReplies([
      reply(
        ChatMessage.assistant().withText("hello"),
        ChatReplyFinishReason.Stop,
      ),
    ]);
    // Runtime callers can supply values outside Pi's auto/none TypeScript union.
    const options = { toolChoice: choice } as SimpleStreamOptions;
    const result = await f.stream(definition, context(), options).result();
    assert.equal(result.stopReason, "error");
    assert.match(result.errorMessage!, /toolChoice.*auto.*none/);
    assert.equal(f.resolutions, 0);
    assert.equal(f.loads, 0);
  }

  for (const strict of ["require", "prefer"] as const) {
    const f = fixture();
    const input = normalizeContext({
      tools: [
        {
          name: "read",
          description: "Read",
          parameters: schema({ path: "string" }),
          constrainedSampling: { type: "json_schema", strict },
        },
      ],
      messages: [{ role: "user", content: "hello", timestamp: 1 }],
    });
    f.setReplies([
      reply(
        ChatMessage.assistant().withText("hello"),
        ChatReplyFinishReason.Stop,
      ),
    ]);
    const result = await f.stream(definition, input).result();
    if (strict === "require") {
      assert.equal(result.stopReason, "error");
      assert.match(
        result.errorMessage!,
        /read.*requires JSON-schema constrained sampling/,
      );
      assert.equal(f.resolutions, 0);
      assert.equal(f.loads, 0);
      const withoutTools = await f
        .stream(definition, input, { toolChoice: "none" })
        .result();
      assert.equal(withoutTools.stopReason, "stop");
    } else {
      assert.equal(result.stopReason, "stop");
      assert.equal(f.loads, 1);
    }
  }
});

test("releasing lets go of the weights whatever the last request came to", async () => {
  for (const outcome of ["failure", "cancel", "no-cache"] as const) {
    const f = fixture();
    const controller = new AbortController();
    if (outcome === "failure")
      f.setChunks([
        new ChatSessionStreamChunkError({
          type: "Backend",
          error: { type: "Other", message: "failed" },
        }),
      ]);
    else
      f.setReplies([
        reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop),
      ]);
    if (outcome === "cancel") f.setOnNext(async () => controller.abort());
    const result = await f
      .stream(definition, context(), {
        sessionId: "s",
        signal: controller.signal,
        cacheRetention: outcome === "no-cache" ? "none" : undefined,
      })
      .result();
    assert.equal(
      result.stopReason,
      outcome === "failure"
        ? "error"
        : outcome === "cancel"
          ? "aborted"
          : "stop",
    );
    assert.equal(f.cache.resident, model.identifier);
    await f.cache.release();
    assert.equal(f.cache.resident, undefined);
    f.setOnNext(async () => {});
    f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
    await f.stream(definition, context(), { sessionId: "next" }).result();
    assert.equal(f.loads, 2, outcome);
  }
});

test("a model loads ahead of its first request, and of the models wished for meanwhile only the last", async () => {
  const f = fixture();
  const progress: (string | undefined)[] = [];
  await f.cache.preload(model, (message) => progress.push(message));
  assert.equal(f.cache.resident, model.identifier);
  assert.deepEqual(progress, [`Loading ${model.name}`, undefined]);
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f.stream(definition, context(), { sessionId: "s" }).result();
  await f.cache.preload(model);
  assert.equal(f.loads, 1);

  const other = (id: string) =>
    Model.external(
      id,
      "local",
      "Local",
      "uzu",
      "Uzu",
      "1",
      [new ModelSpecializationChat(false)],
      new ModelAccessibilityOnDevice(new ModelSourceFilesystem(`/test/${id}`)),
    );
  let release!: () => void;
  let entered!: () => void;
  const busy = new Promise<void>((resolve) => {
    entered = resolve;
  });
  const held = f.cache.exclusive(
    undefined,
    () =>
      new Promise<void>((resolve) => {
        release = resolve;
        entered();
      }),
  );
  await busy;
  // Whatever is asked for while the cache is busy waits, and only the last wish is worth a load.
  const wishes = [
    f.cache.preload(other("first")),
    f.cache.preload(other("second")),
    f.cache.release(),
    f.cache.preload(other("third")),
  ];
  release();
  await held;
  await Promise.all(wishes);
  assert.equal(f.cache.resident, "third");
  assert.equal(f.loads, 2);
});

test("cancellation drains the native stream, releases the lock and discards the session", async () => {
  const f = fixture();
  const abort = new AbortController();
  f.setOnNext(async () => {
    abort.abort();
  });
  f.setReplies([
    reply(
      ChatMessage.assistant().withText("ignored"),
      ChatReplyFinishReason.Stop,
    ),
  ]);
  const result = await collect(
    f.stream(definition, context(), { signal: abort.signal, sessionId: "s" }),
  );
  assert.equal(result.message.stopReason, "aborted");
  assert.equal(f.token.isCancelled, true);
  f.setOnNext(async () => {});
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  assert.equal(
    (await f.stream(definition, context(), { sessionId: "s" }).result())
      .stopReason,
    "stop",
  );
  assert.equal(f.sessions, 2);
});

test("a queued request aborts immediately without letting later requests overtake the active request", async () => {
  const f = fixture();
  let release!: () => void;
  let entered!: () => void;
  const started = new Promise<void>((resolve) => {
    entered = resolve;
  });
  const held = f.cache.exclusive(
    undefined,
    () =>
      new Promise<void>((resolve) => {
        release = resolve;
        entered();
      }),
  );
  await started;
  const controller = new AbortController();
  const waiting = f.stream(definition, context(), {
    signal: controller.signal,
  });
  controller.abort();
  let followingRan = false;
  const following = f.cache.exclusive(undefined, async () => {
    followingRan = true;
  });
  try {
    const result = await Promise.race([
      waiting.result(),
      new Promise<undefined>((resolve) =>
        setImmediate(() => resolve(undefined)),
      ),
    ]);
    assert.equal(
      result?.stopReason,
      "aborted",
      "cancellation must finish while the first request still holds the lock",
    );
    assert.equal(followingRan, false);
    assert.equal(f.loads, 0);
  } finally {
    release();
    await held;
    await following;
  }
  assert.equal(followingRan, true);
  assert.equal((await waiting.result()).stopReason, "aborted");
  const cancelled = await f
    .stream(definition, context(), { signal: AbortSignal.abort() })
    .result();
  assert.equal(cancelled.stopReason, "aborted");
  assert.equal(f.loads, 0);
});

test("cancellation after the final chunk still discards the session", async () => {
  const f = fixture();
  const controller = new AbortController();
  let reads = 0;
  f.setOnNext(async () => {
    if (++reads === 2) controller.abort();
  });
  f.setReplies([
    reply(ChatMessage.assistant().withText("done"), ChatReplyFinishReason.Stop),
  ]);
  const result = await collect(
    f.stream(definition, context(), {
      sessionId: "s",
      signal: controller.signal,
    }),
  );
  assert.equal(result.message.stopReason, "aborted");
  assert.equal(
    result.events.filter((event) => event.type === "done").length,
    0,
  );
  assert.equal(f.token.isCancelled, true);
});

test("partial tool arguments can become valid, and multiple calls retain separate IDs", async () => {
  const f = fixture();
  f.setReplies([
    reply(
      ChatMessage.assistant().withBlock(
        candidate("first", "<function=read>\n<parameter=path>\na"),
      ),
    ),
    reply(
      ChatMessage.assistant()
        .withToolCall(call("first", "read", { path: "a" }))
        .withToolCall(call("second", "read", { path: "b" })),
      ChatReplyFinishReason.ToolCalls,
    ),
  ]);
  const result = await collect(f.stream(definition, context()));
  assert.equal(result.message.stopReason, "toolUse");
  assert.deepEqual(
    result.events
      .filter((event) => event.type === "toolcall_end")
      .map((event) => event.toolCall.id),
    ["first", "second"],
  );
  assert.deepEqual(result.message.content, [
    { type: "toolCall", id: "first", name: "read", arguments: { path: "a" } },
    { type: "toolCall", id: "second", name: "read", arguments: { path: "b" } },
  ]);
});

for (const format of ["Qwen XML", "Muse Glimmer ATEM"]) {
  test(`${format} streams escaped strings as they are written and preserves declared argument types`, async () => {
    const f = fixture();
    const text = 'London — 🙂\n"quoted"\\path\n</parametric>\n';
    const raw =
      format === "Qwen XML"
        ? `<function=write>\n<parameter=path>\n/tmp/a\n</parameter>\n<parameter=content>\n${text}\n</parameter>\n<parameter=count>\n3\n</parameter>\n</function>`
        : `<atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="path">/tmp/a</atem:parameter>\n<atem:parameter name="content">${text}</atem:parameter>\n<atem:parameter name="count">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>`;
    let prefix = "";
    const replies: ChatReply[] = [];
    for (const character of raw) {
      prefix += character;
      replies.push(
        reply(ChatMessage.assistant().withBlock(candidate("write-id", prefix))),
      );
    }
    replies.push(
      reply(
        ChatMessage.assistant().withToolCall(
          call("write-id", "write", {
            path: "/tmp/a",
            content: text,
            count: "3",
          }),
        ),
        ChatReplyFinishReason.ToolCalls,
      ),
    );
    f.setReplies(replies);
    const input = normalizeContext({
      tools: [
        {
          name: "write",
          description: "Write",
          parameters: schema({
            path: "string",
            content: "string",
            count: "integer",
          }),
        },
      ],
      messages: [{ role: "user", content: "Write", timestamp: 1 }],
    });
    const deltas: string[] = [];
    const liveContents: string[] = [];
    const stream = f.stream(definition, input);
    for await (const event of stream) {
      if (event.type !== "toolcall_delta") continue;
      deltas.push(event.delta);
      const block = event.partial.content[0];
      if (
        block?.type === "toolCall" &&
        typeof block.arguments.content === "string"
      )
        liveContents.push(block.arguments.content);
    }
    const result = await stream.result();
    assert.equal(result.stopReason, "toolUse", result.errorMessage);
    assert.ok(liveContents.includes("London"));
    assert.ok(liveContents.every((value) => text.startsWith(value)));
    assert.deepEqual(result.content, [
      {
        type: "toolCall",
        id: "write-id",
        name: "write",
        arguments: { path: "/tmp/a", content: text, count: 3 },
      },
    ]);
    // The pieces of a call are its JSON arguments, cut wherever the model had got to.
    assert.deepEqual(JSON.parse(deltas.join("")), {
      path: "/tmp/a",
      content: text,
      count: 3,
    });
  });
}

test("observer errors cancel generation and payload hooks can replace the native request", async () => {
  const f = fixture();
  f.setReplies([
    reply(ChatMessage.assistant().withText("x"), ChatReplyFinishReason.Stop),
  ]);
  const failed = await f
    .stream(definition, context(), {
      onProviderStreamEvent() {
        throw new Error("observer failed");
      },
    })
    .result();
  assert.equal(failed.errorMessage, "observer failed");
  assert.equal(f.token.isCancelled, true);
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  const success = await f
    .stream(definition, context(), {
      onPayload(payload) {
        // The request is plain data, so a hook that logs or rewrites it as JSON sees all of it.
        assert.deepEqual(JSON.parse(JSON.stringify(payload)), {
          ...prepareInput(context(), definition, info, {}),
          sampling: {},
        });
        return {
          ...(payload as object),
          maxTokens: 64,
          messages: [
            { role: "user", content: [{ type: "text", text: "changed" }] },
          ],
        };
      },
    })
    .result();
  assert.equal(success.stopReason, "stop");
  assert.equal(f.inputs.at(-1)?.at(-1)?.text, "changed");
  assert.equal(f.replyConfigs.at(-1)?.tokenLimit, 64);
  const rejected = await f
    .stream(definition, context(), { onPayload: () => ({ messages: [] }) })
    .result();
  assert.match(rejected.errorMessage!, /onPayload must return/);
});

test("a request's sampling parameters are laid over the model's own", async () => {
  const f = fixture();
  f.setSamplingDefaults(new SamplingParameters(0.7, 20, 0.8));
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f
    .stream({ ...definition, samplingParams: { top_p: 0.9 } }, context(), {
      temperature: 0.2,
    })
    .result();
  const policy = f.replyConfigs[0]!.samplingPolicy;
  assert.ok(policy instanceof SamplingPolicyCustom);
  assert.ok(policy.method instanceof SamplingMethodStochastic);
  assert.deepEqual(
    [policy.method.temperature, policy.method.topK, policy.method.topP],
    [0.2, 20, 0.9],
  );
  const invalid = await f
    .stream(definition, context(), { temperature: -1 })
    .result();
  assert.equal(invalid.errorMessage, "Invalid temperature: -1");
  assert.equal(f.resolutions, 1);
});

test("advertised thinking levels match native efforts without duplicate aliases", () => {
  const profiles: {
    name: string;
    capabilities: ChatModelCapabilities;
    defaultEffort?: ReasoningEffort;
    expected: [ModelThinkingLevel, ReasoningEffort | undefined][];
  }[] = [
    {
      name: "Qwen3.8",
      capabilities: new ChatModelCapabilities(
        true,
        true,
        [
          ReasoningEffort.Disabled,
          ReasoningEffort.Default,
          ReasoningEffort.Low,
          ReasoningEffort.Medium,
          ReasoningEffort.XHigh,
        ],
        true,
        true,
        false,
      ),
      defaultEffort: ReasoningEffort.XHigh,
      expected: [
        ["off", ReasoningEffort.Disabled],
        ["low", ReasoningEffort.Low],
        ["medium", ReasoningEffort.Medium],
        ["xhigh", ReasoningEffort.XHigh],
      ],
    },
    {
      name: "Muse Glimmer",
      capabilities: new ChatModelCapabilities(
        true,
        false,
        [
          ReasoningEffort.Default,
          ReasoningEffort.Low,
          ReasoningEffort.Medium,
          ReasoningEffort.High,
          ReasoningEffort.XHigh,
        ],
        true,
        true,
        false,
      ),
      defaultEffort: ReasoningEffort.High,
      expected: [
        ["low", ReasoningEffort.Low],
        ["medium", ReasoningEffort.Medium],
        ["high", ReasoningEffort.High],
        ["xhigh", ReasoningEffort.XHigh],
      ],
    },
    {
      name: "GPT-OSS",
      capabilities: new ChatModelCapabilities(
        true,
        false,
        [ReasoningEffort.Low, ReasoningEffort.Medium, ReasoningEffort.High],
        true,
        false,
        false,
      ),
      defaultEffort: ReasoningEffort.Medium,
      expected: [
        ["low", ReasoningEffort.Low],
        ["medium", ReasoningEffort.Medium],
        ["high", ReasoningEffort.High],
      ],
    },
    {
      name: "thinking toggle",
      capabilities: info.capabilities,
      defaultEffort: ReasoningEffort.Default,
      expected: [
        ["off", ReasoningEffort.Disabled],
        ["medium", ReasoningEffort.Default],
      ],
    },
    {
      name: "always thinking",
      capabilities: new ChatModelCapabilities(
        true,
        false,
        [],
        true,
        true,
        false,
      ),
      expected: [["medium", ReasoningEffort.Default]],
    },
    {
      name: "no thinking",
      capabilities: new ChatModelCapabilities(
        false,
        false,
        [],
        true,
        true,
        false,
      ),
      expected: [["off", undefined]],
    },
  ];
  for (const profile of profiles) {
    const metadata = new ChatModelInfo(
      65536,
      profile.capabilities,
      profile.defaultEffort,
    );
    const definition = modelDefinition(model, metadata);
    assert.equal(
      definition.reasoning,
      profile.capabilities.supportsReasoning,
      profile.name,
    );
    assert.deepEqual(
      getSupportedThinkingLevels(definition),
      profile.expected.map(([level]) => level),
      profile.name,
    );
    assert.equal(definition.thinkingLevelMap?.minimal, null, profile.name);
    assert.equal(definition.thinkingLevelMap?.max, null, profile.name);
    for (const [level, effort] of profile.expected) {
      const options = { reasoning: level === "off" ? undefined : level };
      assert.equal(
        prepareInput(context(), definition, metadata, options).reasoning,
        effort,
        `${profile.name}: ${level}`,
      );
    }
    for (const requested of [
      "off",
      "minimal",
      "low",
      "medium",
      "high",
      "xhigh",
      "max",
    ] as const) {
      const clamped = clampThinkingLevel(definition, requested);
      assert.ok(
        profile.expected.some(([level]) => level === clamped),
        `${profile.name}: ${requested}`,
      );
    }
  }
});

test("model metadata keeps the model's full context and lists models before download", async () => {
  assert.equal(definition.contextWindow, 65536);
  assert.equal(definition.maxTokens, definition.contextWindow);
  assert.equal(definition.reasoning, true);
  assert.deepEqual(getSupportedThinkingLevels(definition), ["off", "medium"]);
  assert.deepEqual(definition.input, ["text"]);
  assert.equal(definition.id, model.identifier);
  const downloadable = Model.external(
    "trymirai/Qwen3.5-9B-M",
    "test",
    "Test",
    "uzu",
    "Uzu",
    "1",
    [new ModelSpecializationChat(false)],
    new ModelAccessibilityOnDevice(
      new ModelSourceRegistry("0".repeat(40), RegistryProvider.HuggingFace),
    ),
  );
  const pendingInfo = new ChatModelInfo(
    undefined,
    info.capabilities,
    info.defaultReasoningEffort,
  );
  const result = await discoverModels({
    modelsOnDevice: Promise.resolve([model, downloadable]),
    downloadStates: Promise.resolve({
      [downloadable.identifier]: new DownloadState(
        100,
        0,
        new DownloadPhaseNotDownloaded(),
      ),
    }),
    async chatModelInfo(value) {
      if (value.identifier === downloadable.identifier) return pendingInfo;
      return info;
    },
  });
  assert.equal(result.entries.size, 2);
  assert.equal(
    result.entries.get(model.identifier)?.definition.contextWindow,
    65536,
  );
  const entry = result.entries.get("trymirai/Qwen3.5-9B-M")!;
  assert.equal(entry.model.identifier, downloadable.identifier);
  const pending = entry.definition;
  assert.equal(pending.id, "trymirai/Qwen3.5-9B-M");
  assert.match(pending.name, /not downloaded/);
  assert.equal(pending.contextWindow, 0);
  assert.equal(pending.reasoning, true);
  // Pi's sign for a limit it does not know, which is also right for a model that has none.
  assert.equal(modelDefinition(model, pendingInfo).contextWindow, 0);
  assert.equal(modelDefinition(model, pendingInfo).maxTokens, 0);
  assert.match(
    modelDefinition(
      downloadable,
      pendingInfo,
      new DownloadState(100, 40, new DownloadPhaseNotDownloaded()),
    ).name,
    /\(paused\)$/,
  );
  const downloaded = await discoverModels({
    modelsOnDevice: Promise.resolve([downloadable]),
    downloadStates: Promise.resolve({
      [downloadable.identifier]: new DownloadState(
        100,
        100,
        new DownloadPhaseDownloaded(),
      ),
    }),
    async chatModelInfo() {
      return info;
    },
  });
  assert.equal(
    downloaded.entries.get(pending.id)?.definition.name,
    downloadable.name,
  );
  assert.equal(
    downloaded.entries.get(pending.id)?.definition.contextWindow,
    65536,
  );
  const invalid = await discoverModels({
    modelsOnDevice: Promise.resolve([model]),
    downloadStates: Promise.resolve({}),
    async chatModelInfo() {
      throw new Error("bad config");
    },
  });
  assert.match(invalid.errors[0]!, /bad config/);
  // Without a catalog there is nothing to list, and whatever was listed before stays.
  await assert.rejects(
    discoverModels({
      modelsOnDevice: Promise.reject(new Error("registry unreachable")),
      downloadStates: Promise.resolve({}),
      async chatModelInfo() {
        return info;
      },
    }),
    /catalog is unavailable: registry unreachable/,
  );
});

test("model discovery filters tool support and parameter count for downloaded and missing models", async () => {
  const candidates = [
    { id: "small", size: 8_999_999_999, supportsTools: true },
    { id: "minimum", size: 9_000_000_000, supportsTools: true },
    { id: "large", size: 27_000_000_000, supportsTools: true },
    { id: "no-tools", size: 9_000_000_000, supportsTools: false },
    { id: "unknown-size", size: undefined, supportsTools: true },
    { id: "unknown-size-no-tools", size: undefined, supportsTools: false },
  ];
  for (const downloaded of [false, true]) {
    const models = candidates.map(({ id, size }) => {
      const candidate = Model.external(
        `test/${id}`,
        "test",
        "Test",
        "uzu",
        "Uzu",
        "1",
        [new ModelSpecializationChat(false)],
        new ModelAccessibilityOnDevice(
          new ModelSourceRegistry("0".repeat(40), RegistryProvider.HuggingFace),
        ),
      );
      if (size !== undefined)
        candidate.properties = new ModelProperties(
          id,
          size,
          undefined,
          Metadata.external(id),
        );
      return candidate;
    });
    const catalog = await discoverModels({
      modelsOnDevice: Promise.resolve(models),
      downloadStates: Promise.resolve(
        Object.fromEntries(
          models.map((model) => [
            model.identifier,
            new DownloadState(
              100,
              downloaded ? 100 : 0,
              downloaded
                ? new DownloadPhaseDownloaded()
                : new DownloadPhaseNotDownloaded(),
            ),
          ]),
        ),
      ),
      async chatModelInfo(model) {
        const capabilities = info.capabilities;
        capabilities.supportsTools = candidates.find(
          ({ id }) => `test/${id}` === model.identifier,
        )!.supportsTools;
        return new ChatModelInfo(
          65536,
          capabilities,
          info.defaultReasoningEffort,
        );
      },
    });
    assert.deepEqual(
      [...catalog.entries.keys()],
      ["test/minimum", "test/large", "test/unknown-size"],
    );
    assert.deepEqual(catalog.errors, []);
  }
});

test("sessions use Uzu's maximal context and only explicit requests limit output", async () => {
  const f = fixture();
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f.stream(definition, context()).result();
  assert.ok(
    f.instanceConfigs[0]?.contextLength instanceof ContextLengthMaximal,
  );
  assert.equal(f.replyConfigs[0]?.tokenLimit, null);
  f.setReplies([reply(ChatMessage.assistant(), ChatReplyFinishReason.Stop)]);
  await f.stream(definition, context(), { maxTokens: 12345 }).result();
  assert.equal(f.replyConfigs[1]?.tokenLimit, 12345);
});

test("images pass through to vision models, degrade on text-only models, and foreign provider tool calls retain their IDs and arguments", () => {
  const visionModel = Model.external(
    "vision",
    "local",
    "Local",
    "uzu",
    "Uzu",
    "1",
    [new ModelSpecializationChat(true)],
    new ModelAccessibilityOnDevice(new ModelSourceFilesystem("/test/vision")),
  );
  assert.deepEqual(definition.input, ["text"]);
  const visionDefinition = modelDefinition(visionModel, info);
  assert.deepEqual(visionDefinition.input, ["text", "image"]);

  const bytes = Uint8Array.from([0x89, 0x50, 0x4e, 0x47]);
  const picture: ImageContent = {
    type: "image",
    mimeType: "image/png",
    data: Buffer.from(bytes).toString("base64"),
  };
  assert.deepEqual(
    prepareInput(
      normalizeContext({
        messages: [
          {
            role: "user",
            timestamp: 1,
            content: [{ type: "text", text: "what is this?" }, picture],
          },
        ],
      }),
      definition,
      info,
      {},
    ).messages,
    [
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          {
            type: "text",
            text: "[image/png image omitted: this Uzu model reads text only]",
          },
        ],
      },
    ],
  );
  const visionUser = prepareInput(
    normalizeContext({
      messages: [
        {
          role: "user",
          timestamp: 1,
          content: [{ type: "text", text: "what is this?" }, picture],
        },
      ],
    }),
    visionDefinition,
    info,
    {},
  ).messages;
  assert.deepEqual(visionUser, [
    {
      role: "user",
      content: [
        { type: "text", text: "what is this?" },
        { type: "image", data: picture.data, mimeType: "image/png" },
      ],
    },
  ]);
  const nativeUser = nativeMessage(visionUser[0]!);
  assert.equal(nativeUser.content.length, 2);
  assert.ok(nativeUser.content[0] instanceof ChatContentBlockText);
  assert.ok(nativeUser.content[1] instanceof ChatContentBlockImage);
  assert.deepEqual(Array.from(nativeUser.content[1].bytes), Array.from(bytes));

  const reading = emptyMessage(definition);
  reading.stopReason = "toolUse";
  reading.content = [
    { type: "toolCall", id: "id", name: "read", arguments: {} },
  ];
  const toolContext = normalizeContext({
    messages: [
      reading,
      {
        role: "toolResult",
        toolCallId: "id",
        toolName: "read",
        content: [
          { type: "text", text: "Read image file [image/png]" },
          picture,
          { type: "text", text: "after" },
        ],
        isError: false,
        timestamp: 2,
      },
    ],
  });
  assert.deepEqual(prepareInput(toolContext, definition, info, {}).messages, [
    { role: "assistant", content: reading.content },
    {
      role: "tool",
      content: [
        {
          type: "toolResult",
          id: "id",
          name: "read",
          text: "Read image file [image/png]\n[image/png image omitted: this Uzu model reads text only]\nafter",
        },
      ],
    },
  ]);
  const visionTool = prepareInput(
    toolContext,
    visionDefinition,
    info,
    {},
  ).messages;
  assert.deepEqual(visionTool, [
    { role: "assistant", content: reading.content },
    {
      role: "tool",
      content: [
        {
          type: "toolResult",
          id: "id",
          name: "read",
          text: "Read image file [image/png]",
        },
        { type: "image", data: picture.data, mimeType: "image/png" },
        { type: "text", text: "after" },
      ],
    },
  ]);
  const nativeTool = nativeMessage(visionTool[1]!);
  assert.equal(nativeTool.content.length, 3);
  assert.ok(nativeTool.content[0] instanceof ChatContentBlockToolCallResult);
  assert.ok(nativeTool.content[1] instanceof ChatContentBlockImage);
  assert.deepEqual(Array.from(nativeTool.content[1].bytes), Array.from(bytes));
  assert.ok(nativeTool.content[2] instanceof ChatContentBlockText);
  assert.equal(nativeTool.content[2].value, "after");
  const foreign = emptyMessage({ ...definition, provider: "foreign" });
  foreign.stopReason = "toolUse";
  foreign.content = [
    {
      type: "toolCall",
      id: "foreign-id",
      name: "read",
      arguments: { path: "x" },
    },
  ];
  assert.deepEqual(
    prepareInput(
      normalizeContext({
        messages: [
          foreign,
          {
            role: "toolResult",
            toolCallId: "foreign-id",
            toolName: "read",
            content: [{ type: "text", text: "x" }],
            isError: false,
            timestamp: 1,
          },
        ],
      }),
      definition,
      info,
      {},
    ).messages[0]?.content,
    foreign.content,
  );
  foreign.stopReason = "aborted";
  assert.deepEqual(
    prepareInput(
      normalizeContext({
        messages: [
          foreign,
          {
            role: "toolResult",
            toolCallId: "foreign-id",
            toolName: "read",
            content: [{ type: "text", text: "Cancelled" }],
            isError: true,
            timestamp: 1,
          },
        ],
      }),
      definition,
      info,
      {},
    ).messages,
    [],
  );
});

test("reasoning returns only to the model that wrote it, and a call nobody answered is answered", () => {
  const written = (base: AssistantMessage): AssistantMessage => ({
    ...base,
    stopReason: "toolUse",
    content: [
      { type: "thinking", thinking: "let me look" },
      { type: "thinking", thinking: " \n" },
      { type: "thinking", thinking: "", redacted: true },
      { type: "text", text: "Looking." },
      { type: "toolCall", id: "first", name: "read", arguments: { path: "a" } },
      {
        type: "toolCall",
        id: "second",
        name: "read",
        arguments: { path: "b" },
      },
    ],
  });
  const calls = [
    { type: "toolCall", id: "first", name: "read", arguments: { path: "a" } },
    { type: "toolCall", id: "second", name: "read", arguments: { path: "b" } },
  ];
  const answer = {
    role: "toolResult" as const,
    toolCallId: "first",
    toolName: "read",
    content: [{ type: "text" as const, text: "contents of a" }],
    isError: false,
    timestamp: 2,
  };
  const prepared = prepareInput(
    normalizeContext({
      messages: [
        written(emptyMessage({ ...definition, id: "another-model" })),
        answer,
        { role: "user", content: "and now?", timestamp: 3 },
        written(emptyMessage(definition)),
      ],
    }),
    definition,
    info,
    {},
  ).messages;
  const unanswered = (id: string) => ({
    role: "tool",
    content: [
      { type: "toolResult", id, name: "read", text: "No result provided" },
    ],
  });
  assert.deepEqual(prepared, [
    {
      role: "assistant",
      content: [{ type: "text", text: "Looking." }, ...calls],
    },
    {
      role: "tool",
      content: [
        {
          type: "toolResult",
          id: "first",
          name: "read",
          text: "contents of a",
        },
      ],
    },
    unanswered("second"),
    { role: "user", content: [{ type: "text", text: "and now?" }] },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "let me look" },
        { type: "text", text: "Looking." },
        ...calls,
      ],
    },
    unanswered("first"),
    unanswered("second"),
  ]);
});

test("requests report the speed the engine measured", async () => {
  let reports = 0;
  const recorded: RequestStats[] = [];
  const monitor = new RequestMonitor(
    () => reports++,
    (stats) => recorded.push(stats),
  );
  const f = fixture(monitor);
  const measured = new ChatReply(
    ChatMessage.assistant().withText("ok"),
    new ChatReplyStats(2, 0.5, 400, 12.5, 64, 32, 12),
    ChatReplyFinishReason.Stop,
  );
  const first = context();
  f.setReplies([measured]);
  const answer = await f.stream(definition, first, { sessionId: "s" }).result();
  const next = normalizeContext({ messages: [...first.messages, answer] });
  f.setReplies([measured]);
  await f.stream(definition, next, { sessionId: "s" }).result();
  const [cold, warm] = recorded;
  assert.ok(cold && warm);
  for (const stats of [cold, warm]) {
    assert.equal(stats.model, definition.id);
    assert.equal(stats.seconds, 2);
    assert.equal(stats.timeToFirstToken, 0.5);
    assert.equal(stats.prefillTokensPerSecond, 400);
    assert.equal(stats.generateTokensPerSecond, 12.5);
    assert.equal(stats.input, 64);
    assert.equal(stats.cached, 32);
    assert.equal(stats.output, 12);
    assert.equal(stats.stopReason, "stop");
    assert.equal(stats.error, undefined);
  }
  assert.equal(monitor.latest, warm);
  assert.ok(reports > 2);
});

test("a request that never reaches the engine still reports why it failed", async () => {
  const recorded: RequestStats[] = [];
  const f = fixture(
    new RequestMonitor(undefined, (stats) => recorded.push(stats)),
  );
  const result = await f
    .stream(definition, context(), { deferred: true })
    .result();
  assert.equal(result.errorMessage, "Uzu does not support deferred generation");
  assert.equal(recorded.length, 1);
  const stats = recorded[0]!;
  assert.equal(stats.stopReason, "error");
  assert.equal(stats.error, "Uzu does not support deferred generation");
  assert.ok(stats.seconds >= 0);
  assert.equal(stats.input, 0);
});
