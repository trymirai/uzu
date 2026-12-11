import {
  clampThinkingLevel,
  type Model,
  type SimpleStreamOptions,
} from "@earendil-works/pi-ai";
import {
  ChatReplyConfig,
  SamplingMethodGreedy,
  SamplingMethodStochastic,
  SamplingSeedCustom,
  type SamplingParameters,
} from "@trymirai/uzu";

/**
 * The sampling parameters Uzu takes, under the names Pi's `samplingParams` uses for
 * OpenAI-compatible servers. Parameters Uzu has no equivalent for are left out, as Pi's other
 * providers leave out what they do not understand.
 */
export interface Sampling {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  repetition_penalty?: number;
  seed?: number;
}

const integers: ReadonlySet<keyof Sampling> = new Set(["top_k", "seed"]);
const names = [
  "temperature",
  "top_p",
  "top_k",
  "min_p",
  "repetition_penalty",
  "seed",
] as const satisfies readonly (keyof Sampling)[];

/**
 * What the request asks for, in Pi's order of precedence: the model's `samplingParams`, those of
 * its thinking level, then the request's, all of which override the request's `temperature`.
 */
export function resolveSampling(
  model: Model<string>,
  options: SimpleStreamOptions,
): Sampling {
  const level = clampThinkingLevel(model, options.reasoning ?? "off");
  const requested: Record<string, unknown> = {
    temperature: options.temperature,
    ...model.samplingParams,
    ...model.samplingParamsByThinkingLevel?.[level],
    ...options.samplingParams,
  };
  const sampling: Sampling = {};
  for (const name of names) {
    const value = requested[name];
    if (value === undefined || value === null) continue;
    if (
      typeof value !== "number" ||
      !Number.isFinite(value) ||
      (integers.has(name) && !Number.isSafeInteger(value)) ||
      (name === "temperature" && value < 0)
    )
      throw new Error(`Invalid ${name}: ${String(value)}`);
    sampling[name] = value;
  }
  return sampling;
}

/**
 * Parameters the request leaves out keep the model's own values: a request that only sets a
 * temperature still samples with the top-k and top-p its model was tuned for.
 */
export function replyConfig(
  maxTokens: number | undefined,
  { seed, ...asked }: Sampling,
  defaults: SamplingParameters | null,
): ChatReplyConfig {
  let config = ChatReplyConfig.create()
    // Pi runs the tools; the engine must hand each call back instead of answering it.
    .withToolTurnLimit(0)
    .withTokenLimit(maxTokens);
  if (seed !== undefined)
    config = config.withSamplingSeed(new SamplingSeedCustom(seed));
  if (Object.keys(asked).length) {
    const temperature = asked.temperature ?? defaults?.temperature;
    config = config.withSamplingMethod(
      temperature === 0
        ? new SamplingMethodGreedy()
        : new SamplingMethodStochastic(
            temperature,
            asked.top_k ?? defaults?.topK,
            asked.top_p ?? defaults?.topP,
            asked.min_p ?? defaults?.minP,
            asked.repetition_penalty ?? defaults?.repetitionPenalty,
            defaults?.suffixRepetitionLength,
          ),
    );
  }
  return config;
}
