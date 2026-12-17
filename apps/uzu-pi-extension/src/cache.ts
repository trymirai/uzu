import type { AssistantMessage } from "@earendil-works/pi-ai";
import {
  ChatConfig,
  ContextLengthMaximal,
  type ChatInstance,
  type ChatSession,
  type Engine,
  type Model,
} from "@trymirai/uzu";
import { abortable } from "./abort.js";
import {
  assistantInput,
  nativeMessage,
  nativePreamble,
  type Input,
} from "./messages.js";

type Progress = (message?: string) => void;

// A single resident model and KV cache bound memory use. Requests serialize, including
// cancellation cleanup, so another turn can never race a native session still generating.
export class SessionCache {
  private tail: Promise<void> = Promise.resolve();
  private instance?: ChatInstance;
  private session?: ChatSession;
  private modelKey?: string;
  /** The model the latest preload asked for, so that one overtaken while it waited is skipped. */
  private wanted?: string;
  private sessionId?: string;
  private settings?: string;
  private history: string[] = [];

  constructor(
    private readonly engine: () => Promise<
      Pick<Engine, "chatInstance" | "chatWithInstance">
    >,
  ) {}

  /** The model whose weights are loaded. */
  get resident(): string | undefined {
    return this.modelKey;
  }

  async exclusive<T>(
    signal: AbortSignal | undefined,
    run: () => Promise<T>,
  ): Promise<T> {
    const previous = this.tail;
    let release!: () => void;
    const finished = new Promise<void>((resolve) => {
      release = resolve;
    });
    // A cancelled waiter can finish immediately, but its successor must still
    // wait for the active request to finish using native state.
    this.tail = previous.then(() => finished);
    try {
      await abortable(previous, signal);
      signal?.throwIfAborted();
      return await run();
    } finally {
      release();
    }
  }

  /**
   * Loads the model's weights before a request needs them. The engine cannot stop a load it has
   * begun, so one that is no longer wanted runs to its end and is dropped; of those still waiting
   * only the latest is served.
   */
  preload(model: Model, onProgress?: Progress): Promise<void> {
    this.wanted = model.identifier;
    return this.exclusive(undefined, async () => {
      if (this.wanted === model.identifier) await this.load(model, onProgress);
    });
  }

  private async load(model: Model, onProgress?: Progress) {
    if (model.identifier === this.modelKey) return;
    this.clear();
    onProgress?.(`Loading ${model.name}`);
    try {
      this.instance = await (
        await this.engine()
      ).chatInstance(
        model,
        ChatConfig.create().withContextLength(new ContextLengthMaximal()),
      );
    } finally {
      onProgress?.();
    }
    this.modelKey = model.identifier;
  }

  async prepare(
    model: Model,
    sessionId: string | undefined,
    input: Input,
    retain: boolean,
    onProgress?: Progress,
  ) {
    await this.load(model, onProgress);
    const settings = JSON.stringify([
      input.system,
      input.tools,
      input.reasoning,
    ]);
    const history = input.messages.map((message) => JSON.stringify(message));
    // TODO(kv-reuse): the engine keeps its KV state only for a request that extends everything it
    // has seen, so `history` mirrors what it holds and anything else starts over: an aborted
    // reply, a /tree jump, a summary. Once the engine can cut its state back to a shared prefix,
    // hand it the whole transcript, drop this mirror, and stop discarding the session on failure
    // (see `invalidate` in stream.ts).
    const continues =
      retain &&
      sessionId !== undefined &&
      sessionId === this.sessionId &&
      settings === this.settings &&
      this.history.length <= history.length &&
      this.history.every((message, index) => message === history[index]);
    if (!this.session)
      this.session = await (
        await this.engine()
      ).chatWithInstance(this.instance!);
    else if (!continues) await this.session.reset();
    const offset = continues ? this.history.length : 0;
    const messages = input.messages.slice(offset).map(nativeMessage);
    if (!continues) messages.unshift(...nativePreamble(input));
    this.sessionId = retain ? sessionId : undefined;
    this.settings = settings;
    this.history = history;
    return { session: this.session, messages };
  }

  complete(message: AssistantMessage) {
    this.history.push(JSON.stringify(assistantInput(message, true)));
  }

  /** Forgets the conversation the engine holds; the weights stay. */
  invalidate() {
    this.session = undefined;
    this.sessionId = undefined;
    this.settings = undefined;
    this.history = [];
  }

  private clear() {
    this.invalidate();
    this.instance = undefined;
    this.modelKey = undefined;
  }

  /**
   * Lets go of the weights once nothing is using them; given a model, only if they are its own.
   * The decision is made in turn with the work on the cache, so a model that is still loading is
   * let go when it has loaded. The bindings have no way to free a model on request, so the memory
   * returns when the runtime next collects the dropped handles.
   */
  release(model?: string): Promise<void> {
    if (model === undefined || model === this.wanted) this.wanted = undefined;
    return this.exclusive(undefined, async () => {
      if (model === undefined || model === this.modelKey) this.clear();
    });
  }
}
