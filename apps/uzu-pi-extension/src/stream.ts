import {
  createAssistantMessageEventStream,
  getCurrentTools,
  ToolCallArgumentsStream,
  type AssistantMessage,
  type AssistantMessageEventStream,
  type Model,
  type SimpleStreamOptions,
  type ToolCall as PiToolCall,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
  ChatContentBlockToolCallCandidate,
  ChatContentBlockToolCall,
  ChatReplyFinishReason,
  ChatSessionStreamChunkError,
  ChatSessionStreamChunkReplies,
  ToolCallArgumentStream,
  type ToolCall,
  type ToolNamespace,
  type ChatModelInfo,
  type ChatReply,
  type ChatSessionStream,
  type Model as UzuModel,
} from "@trymirai/uzu";
import { SessionCache } from "./cache.js";
import { nativeTools, prepareInput, type Input } from "./messages.js";
import { replyConfig, resolveSampling, type Sampling } from "./sampling.js";
import { sample, type RequestMonitor, type RequestOutcome } from "./stats.js";

/**
 * What a request sends to the engine, as plain data: this is the payload Pi's
 * `before_provider_request` hook is shown and may replace.
 */
export interface Request extends Input {
  maxTokens?: number;
  sampling: Sampling;
}

/**
 * The engine hands over arguments it could not parse under this key, so that chat templates
 * always see an object (`UNPARSED_ARGUMENTS_KEY` in nagare).
 */
const UNPARSED_ARGUMENTS = "__uzu_unparsed_arguments";

export function emptyMessage(model: Model<string>): AssistantMessage {
  return {
    role: "assistant",
    content: [],
    api: model.api,
    provider: model.provider,
    model: model.id,
    stopReason: "pending",
    timestamp: Date.now(),
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
  };
}

interface Call {
  index?: number;
  /** Turns what the model has written of the call into pieces of its JSON arguments. */
  readonly native: ToolCallArgumentStream;
  /** Reads those pieces as they come, for the arguments shown while the call streams. */
  readonly arguments: ToolCallArgumentsStream;
  /** What the model has written of the call so far. */
  raw: string;
  /** The finished call as the engine reported it; set once the call may no longer change. */
  finished?: string;
}

/**
 * Turns the engine's replies, each the whole message so far, into Pi's events. A block ends when
 * the next one begins, so reasoning closes as the answer starts and a tool call as it completes.
 */
export class ReplyEvents {
  private readonly seen = { thinking: "", text: "" };
  private open?: { kind: "thinking" | "text"; index: number };
  private readonly calls = new Map<string, Call>();
  /** Whether the reply ended inside a tool call, which the engine cannot continue from. */
  unfinished = false;

  constructor(
    readonly message: AssistantMessage,
    private readonly stream: AssistantMessageEventStream,
    private readonly tools: ToolNamespace[],
  ) {}

  update(reply: ChatReply) {
    if (reply.finishReason === ChatReplyFinishReason.ContextLimitReached)
      throw new Error("context_length_exceeded: Uzu context limit reached");
    this.prose("thinking", reply.message.reasoning ?? "");
    this.prose("text", reply.message.text ?? "");
    for (const content of reply.message.content) {
      const finished = content instanceof ChatContentBlockToolCall;
      if (!finished && !(content instanceof ChatContentBlockToolCallCandidate))
        continue;
      const id = finished ? content.value.identifier : content.identifier;
      if (!id) throw new Error("Uzu returned a tool call without an ID");
      let call = this.calls.get(id);
      if (!call) {
        call = {
          native: ToolCallArgumentStream.create(this.tools),
          arguments: new ToolCallArgumentsStream(),
          raw: "",
        };
        this.calls.set(id, call);
      }
      if (call.finished !== undefined) {
        if (!finished || call.finished !== signature(content.value))
          throw new Error("Uzu revised a completed tool call");
      } else if (finished) {
        this.finishCall(id, call, content.value);
      } else {
        const value: unknown = JSON.parse(content.value.json);
        call.raw = typeof value === "string" ? value : content.value.json;
        const delta = call.native.update(call.raw);
        this.extendCall(id, call, delta.name, delta.arguments);
      }
    }
    const cached = reply.stats.tokensCountInputCached ?? 0;
    const input = reply.stats.tokensCountInput ?? 0;
    this.message.usage.input = input;
    this.message.usage.cacheRead = cached;
    this.message.usage.output = reply.stats.tokensCountOutput ?? 0;
    this.message.usage.totalTokens =
      this.message.usage.input + cached + this.message.usage.output;
  }

  private prose(kind: "thinking" | "text", value: string) {
    if (!value.startsWith(this.seen[kind]))
      throw new Error(`Uzu revised streamed ${kind}`);
    const delta = value.slice(this.seen[kind].length);
    if (!delta) return;
    this.seen[kind] = value;
    if (this.open?.kind !== kind) {
      this.close();
      this.open = { kind, index: this.message.content.length };
      this.message.content.push(
        kind === "text"
          ? { type: "text", text: "" }
          : { type: "thinking", thinking: "" },
      );
      this.stream.push({
        type: `${kind}_start`,
        contentIndex: this.open.index,
        partial: this.message,
      });
    }
    const block = this.message.content[this.open.index]!;
    if (block.type === "text") block.text += delta;
    else if (block.type === "thinking") block.thinking += delta;
    this.stream.push({
      type: `${kind}_delta`,
      contentIndex: this.open.index,
      delta,
      partial: this.message,
    });
  }

  /** Ends the reasoning or text being written, because something else follows it. */
  private close() {
    if (!this.open) return;
    const contentIndex = this.open.index;
    this.open = undefined;
    const block = this.message.content[contentIndex]!;
    if (block.type === "text")
      this.stream.push({
        type: "text_end",
        contentIndex,
        content: block.text,
        partial: this.message,
      });
    else if (block.type === "thinking")
      this.stream.push({
        type: "thinking_end",
        contentIndex,
        content: block.thinking,
        partial: this.message,
      });
  }

  private block(call: Call): PiToolCall {
    const block =
      call.index === undefined ? undefined : this.message.content[call.index];
    if (block?.type !== "toolCall")
      throw new Error("Invalid tool content index");
    return block;
  }

  /** A call appears once its name is known; each piece of its arguments then extends it. */
  private extendCall(id: string, call: Call, name: string, delta: string) {
    if (!name) return;
    if (call.index === undefined) {
      this.close();
      call.index = this.message.content.length;
      this.message.content.push({ type: "toolCall", id, name, arguments: {} });
      this.stream.push({
        type: "toolcall_start",
        contentIndex: call.index,
        partial: this.message,
      });
    }
    if (!delta) return;
    this.block(call).arguments = call.arguments.append(delta);
    this.stream.push({
      type: "toolcall_delta",
      contentIndex: call.index,
      delta,
      partial: this.message,
    });
  }

  private finishCall(id: string, call: Call, finished: ToolCall) {
    call.finished = signature(finished);
    const unparsed = unparsedArguments(finished);
    if (unparsed === undefined) {
      const delta = call.native.finish(finished);
      this.extendCall(id, call, delta.name, delta.arguments);
      Object.assign(this.block(call), call.arguments.finish());
    } else {
      this.extendCall(id, call, finished.name, "");
      this.fail(call, "Tool arguments must be a JSON object", unparsed);
    }
    this.endCall(call);
  }

  /**
   * Marks a call whose arguments cannot be used. Pi does not run it and tells the model why, with
   * what the model wrote, so that it can issue the call again.
   */
  private fail(call: Call, problem: string, received: string) {
    const block = this.block(call);
    block.arguments = {};
    block.argumentsError = `${problem}\n\nReceived arguments:\n${received}`;
  }

  private endCall(call: Call) {
    const toolCall = this.block(call);
    this.stream.push({
      type: "toolcall_end",
      contentIndex: call.index!,
      toolCall,
      partial: this.message,
    });
  }

  finish(reply: ChatReply) {
    const reason = reply.finishReason;
    switch (reason) {
      case ChatReplyFinishReason.Stop:
      case ChatReplyFinishReason.Length:
      case ChatReplyFinishReason.ToolCalls:
        break;
      case ChatReplyFinishReason.ContextLimitReached:
        throw new Error("context_length_exceeded: Uzu context limit reached");
      case ChatReplyFinishReason.Cancelled:
        throw new DOMException("Uzu generation cancelled", "AbortError");
      case ChatReplyFinishReason.Rejected:
        throw new Error("Uzu rejected the request");
      default:
        throw new Error("Uzu stream ended without a finish reason");
    }
    const present = new Set(
      reply.message.content.map((content) =>
        content instanceof ChatContentBlockToolCall
          ? content.value.identifier
          : content instanceof ChatContentBlockToolCallCandidate
            ? content.identifier
            : undefined,
      ),
    );
    this.close();
    for (const [id, call] of this.calls) {
      if (!present.has(id)) throw new Error("Uzu removed a streamed tool call");
      if (call.finished !== undefined) continue;
      this.unfinished = true;
      if (call.index === undefined) {
        // Cut off before it had a name, there is no call to speak of.
        if (reason === ChatReplyFinishReason.Length) continue;
        throw new Error("Uzu returned an unfinished tool call");
      }
      this.fail(call, "The tool call was not completed", call.raw);
      this.endCall(call);
    }
    const calls = this.message.content.some(
      (block) => block.type === "toolCall",
    );
    if (reason === ChatReplyFinishReason.Length) {
      // Pi answers every call of a reply that ran out of tokens with an error, complete or not.
      this.message.stopReason = "length";
    } else if (reason === ChatReplyFinishReason.ToolCalls) {
      if (!calls) throw new Error("Uzu returned no complete tool calls");
      this.message.stopReason = "toolUse";
    } else {
      if (calls)
        throw new Error("Uzu stopped before completing its tool calls");
      this.message.stopReason = "stop";
    }
  }
}

function signature(call: ToolCall): string {
  return JSON.stringify([call.name, call.arguments.json]);
}

/** What the model wrote for the arguments of a call, when the engine could not read it as an object. */
function unparsedArguments(call: ToolCall): string | undefined {
  const value: unknown = JSON.parse(call.arguments.json);
  if (!value || typeof value !== "object" || !(UNPARSED_ARGUMENTS in value))
    return undefined;
  const unparsed = value[UNPARSED_ARGUMENTS];
  return typeof unparsed === "string" ? unparsed : JSON.stringify(unparsed);
}

function asRequest(payload: unknown): Request {
  if (
    !payload ||
    typeof payload !== "object" ||
    !("system" in payload && typeof payload.system === "string") ||
    !("tools" in payload && Array.isArray(payload.tools)) ||
    !("messages" in payload && Array.isArray(payload.messages)) ||
    !("sampling" in payload && payload.sampling) ||
    typeof payload.sampling !== "object"
  )
    throw new Error(
      "onPayload must return the Uzu request it was given, or a changed copy of it",
    );
  return payload as Request;
}

export interface ResolvedModel {
  model: UzuModel;
  info: ChatModelInfo;
}

export function createStream(
  cache: SessionCache,
  resolveModel: (
    id: string,
    signal?: AbortSignal,
  ) => Promise<ResolvedModel | undefined>,
  monitor?: RequestMonitor,
  onProgress?: (message?: string) => void,
) {
  return (
    model: Model<string>,
    context: TranscriptContext,
    options: SimpleStreamOptions = {},
  ): AssistantMessageEventStream => {
    const stream = createAssistantMessageEventStream();
    const message = emptyMessage(model);
    void cache
      .exclusive(options.signal, async () => {
        let native: ChatSessionStream | undefined;
        let last: ChatReply | undefined;
        // Everything before the engine's own clock starts is queueing, preparation, and parsing.
        const started = performance.now();
        const elapsed = () => (performance.now() - started) / 1000;
        const abort = () => native?.cancelToken.cancel();
        options.signal?.addEventListener("abort", abort, { once: true });
        try {
          if (options.deferred)
            throw new Error("Uzu does not support deferred generation");
          if (options.fetch)
            throw new Error(
              "Uzu runs locally and cannot use a custom fetch implementation",
            );
          if (
            options.toolChoice !== undefined &&
            options.toolChoice !== "auto" &&
            options.toolChoice !== "none"
          )
            throw new Error('Uzu supports only toolChoice "auto" and "none"');
          if (options.toolChoice !== "none") {
            for (const tool of getCurrentTools(context.messages)) {
              if (
                tool.constrainedSampling &&
                tool.constrainedSampling.type === "json_schema" &&
                tool.constrainedSampling.strict === "require"
              )
                throw new Error(
                  `Tool "${tool.name}" requires JSON-schema constrained sampling, which this Uzu adapter does not support`,
                );
            }
          }
          if (
            options.maxTokens !== undefined &&
            (!Number.isSafeInteger(options.maxTokens) ||
              options.maxTokens < 1 ||
              options.maxTokens > 0xffffffff)
          )
            throw new Error(
              "maxTokens must be an integer between 1 and 4294967295",
            );
          const sampling = resolveSampling(model, options);
          const entry = await resolveModel(model.id, options.signal);
          if (!entry) throw new Error(`Uzu model is unavailable: ${model.id}`);
          let request: Request = {
            ...prepareInput(context, model, entry.info, options),
            maxTokens: options.maxTokens,
            sampling,
          };
          const replacement = await options.onPayload?.(request, model);
          if (replacement !== undefined) request = asRequest(replacement);
          options.signal?.throwIfAborted();
          const events = new ReplyEvents(message, stream, nativeTools(request));
          const prepared = await cache.prepare(
            entry.model,
            options.sessionId,
            request,
            options.cacheRetention !== "none",
            onProgress,
          );
          const config = replyConfig(
            request.maxTokens,
            request.sampling,
            await prepared.session.samplingDefaults,
          );
          // Read when publishing, because the stop reason is only known once the reply ends.
          const outcome = (): RequestOutcome => ({
            stopReason: message.stopReason,
          });
          options.signal?.throwIfAborted();
          native = await prepared.session.replyWithStream(
            prepared.messages,
            config,
          );
          if (options.signal?.aborted) abort();
          stream.push({ type: "start", partial: message });
          for await (const chunk of native) {
            await options.onProviderStreamEvent?.(chunk, model);
            options.signal?.throwIfAborted();
            if (chunk instanceof ChatSessionStreamChunkError) {
              if (
                chunk.error.type === "Backend" &&
                chunk.error.error.type === "ContextOverflow"
              )
                throw new Error(
                  "context_length_exceeded: Uzu input exceeds the context window",
                );
              throw new Error(JSON.stringify(chunk.error));
            }
            if (chunk instanceof ChatSessionStreamChunkReplies) {
              if (chunk.replies.length !== 1)
                throw new Error(
                  "Expected one Uzu reply with automatic tools disabled",
                );
              last = chunk.replies[0]!;
              events.update(last);
              // The engine reports rates as it generates, so the status can move while it works.
              monitor?.observe(sample(model.id, last, elapsed(), outcome()));
            } else
              throw new Error("Unexpected automatic tool execution in Uzu");
          }
          options.signal?.throwIfAborted();
          if (!last) throw new Error("Uzu returned no response");
          if (
            last.finishReason === ChatReplyFinishReason.ToolCalls &&
            !entry.info.capabilities.supportsMultipleToolCalls &&
            last.message.toolCalls.length > 1
          )
            throw new Error(
              "This Uzu model returned more tool calls than its encoding supports",
            );
          events.finish(last);
          monitor?.record(sample(model.id, last, elapsed(), outcome()));
          cache.complete(message);
          if (
            options.cacheRetention === "none" ||
            options.sessionId === undefined ||
            // The engine re-reads a reply that ends inside a tool call from the start anyway.
            events.unfinished
          )
            cache.invalidate();
          stream.push({
            type: "done",
            reason: message.stopReason as "stop" | "length" | "toolUse",
            message,
          });
        } catch (error) {
          abort();
          // Drain cancellation before releasing the lock or model. Native tasks own
          // their state until the stream closes, even after an observer throws.
          if (native) {
            try {
              while ((await native.next()) !== null) {}
            } catch {}
          }
          // TODO(kv-reuse): a reply that was cut short leaves the engine holding part of it, and
          // there is no way to take that back, so the next request reads the transcript afresh.
          cache.invalidate();
          const aborted =
            options.signal?.aborted ||
            (error instanceof Error && error.name === "AbortError");
          monitor?.record(
            sample(model.id, last, elapsed(), {
              stopReason: aborted ? "aborted" : "error",
              error: aborted
                ? undefined
                : error instanceof Error
                  ? error.message
                  : String(error),
            }),
          );
          throw error;
        } finally {
          options.signal?.removeEventListener("abort", abort);
        }
      })
      .catch((error: unknown) => {
        message.stopReason =
          options.signal?.aborted ||
          (error instanceof Error && error.name === "AbortError")
            ? "aborted"
            : "error";
        message.errorMessage =
          error instanceof Error ? error.message : String(error);
        stream.push({
          type: "error",
          reason: message.stopReason,
          error: message,
        });
      })
      .finally(() => stream.end());
    return stream;
  };
}
