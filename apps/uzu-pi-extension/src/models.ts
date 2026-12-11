import {
  clampThinkingLevel,
  type Model,
  type ThinkingLevel,
  type ThinkingLevelMap,
} from "@earendil-works/pi-ai";
import {
  ReasoningEffort,
  type ChatModelInfo,
  type DownloadState,
  type Engine,
  type Model as UzuModel,
} from "@trymirai/uzu";

export const providerId = "uzu";
export const api = "uzu-local";

/**
 * Models with fewer parameters are listed nowhere. They follow instructions too loosely to be
 * given tools that run commands and edit files, which Pi does without a sandbox. Whoever has a
 * reason to run one anyway can lower this.
 */
const MINIMUM_PARAMETERS = 9_000_000_000;

const levels = {
  low: ReasoningEffort.Low,
  medium: ReasoningEffort.Medium,
  high: ReasoningEffort.High,
  xhigh: ReasoningEffort.XHigh,
} as const;

/** A model the engine lists, with what the adapter needs to offer and run it. */
export interface ModelEntry {
  readonly model: UzuModel;
  readonly info: ChatModelInfo;
  /** Absent for a model directory the user keeps, which the engine does not download or delete. */
  readonly state?: DownloadState;
  readonly definition: Model<typeof api>;
}

export interface Catalog {
  readonly entries: ReadonlyMap<string, ModelEntry>;
  readonly definitions: readonly Model<typeof api>[];
  /** Models the engine lists but whose configuration could not be read. */
  readonly errors: readonly string[];
}

/** Whether the model's files are in place: a directory the user keeps, or a finished download. */
export function isOnDisk(model: UzuModel, state?: DownloadState): boolean {
  return !!model.filesystemPath || !!state?.isDownloaded;
}

export function modelDefinition(
  model: UzuModel,
  info: ChatModelInfo,
  state?: DownloadState,
): Model<typeof api> {
  const thinkingLevelMap: ThinkingLevelMap = { minimal: null, max: null };
  const efforts = info.capabilities.reasoningEfforts;
  const fallback = info.defaultReasoningEffort ?? ReasoningEffort.Default;
  const hasLevels = Object.values(levels).some((effort) =>
    efforts.includes(effort),
  );
  thinkingLevelMap.off =
    info.capabilities.supportsDisableReasoning ||
    !info.capabilities.supportsReasoning
      ? ReasoningEffort.Disabled
      : null;
  for (const [level, effort] of Object.entries(levels)) {
    thinkingLevelMap[level as keyof typeof levels] = !info.capabilities
      .supportsReasoning
      ? null
      : efforts.includes(effort)
        ? effort
        : !hasLevels && level === "medium"
          ? fallback
          : null;
  }
  return {
    id: model.identifier,
    // Pi's picker has no place for a status, so a model that is not ready says so in its name.
    name: isOnDisk(model, state)
      ? model.name
      : `${model.name} (${(state?.name ?? "Not Downloaded").toLowerCase()})`,
    api,
    provider: providerId,
    baseUrl: "",
    input: model.isVisionCapable ? ["text", "image"] : ["text"],
    reasoning: info.capabilities.supportsReasoning,
    thinkingLevelMap,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    // Zero is Pi's unknown: the limit is read from the model's files, and some models have none.
    contextWindow: info.contextLength ?? 0,
    maxTokens: info.contextLength ?? 0,
  };
}

/**
 * The effort a request asks the model for. `thinkingLevelMap` is the one table of what each Pi
 * level means for a model, so `models.json` overrides of it reach the engine too.
 */
export function reasoningEffort(
  model: Model<string>,
  requested?: ThinkingLevel,
): ReasoningEffort | undefined {
  if (!model.reasoning) return undefined;
  const level = clampThinkingLevel(model, requested ?? "off");
  const effort = model.thinkingLevelMap?.[level] ?? ReasoningEffort.Default;
  if (!Object.values<string>(ReasoningEffort).includes(effort))
    throw new Error(
      `Uzu has no reasoning effort "${effort}", which ${model.id} maps thinking level "${level}" to`,
    );
  return effort as ReasoningEffort;
}

/** Lists the chat models the engine knows that are fit for Pi. Fails when the engine has no catalog. */
export async function discoverModels(
  engine: Pick<Engine, "modelsOnDevice" | "chatModelInfo" | "downloadStates">,
  signal?: AbortSignal,
): Promise<Catalog> {
  let models: UzuModel[];
  let states: Awaited<Engine["downloadStates"]>;
  try {
    models = await engine.modelsOnDevice;
    states = await engine.downloadStates;
  } catch (error) {
    // No registry and no saved copy. The engine tries again when next asked.
    throw new Error(
      `The Uzu model catalog is unavailable: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  const entries = new Map<string, ModelEntry>();
  const errors: string[] = [];
  for (const model of models) {
    signal?.throwIfAborted();
    if (!model.isChatCapable) continue;
    const parameters = model.properties?.size;
    if (parameters !== undefined && parameters < MINIMUM_PARAMETERS) continue;
    try {
      const info = await engine.chatModelInfo(model);
      // Pi is an agent: a model that cannot call tools has nothing to do in it.
      if (!info?.capabilities.supportsTools) continue;
      const state = states[model.identifier];
      const definition = modelDefinition(model, info, state);
      entries.set(definition.id, { model, info, state, definition });
    } catch (error) {
      errors.push(
        `${model.name}: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
  }
  signal?.throwIfAborted();
  return {
    entries,
    definitions: [...entries.values()].map((entry) => entry.definition),
    errors,
  };
}
