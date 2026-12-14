import assert from "node:assert/strict";
import { test } from "node:test";
import type { Model } from "@earendil-works/pi-ai";
import {
  SamplingMethodGreedy,
  SamplingMethodStochastic,
  SamplingParameters,
  SamplingPolicyCustom,
  SamplingPolicyDefault,
  SamplingSeedCustom,
  SamplingSeedDefault,
} from "@trymirai/uzu";
import { replyConfig, resolveSampling } from "../src/sampling.js";

const model = (extra: Partial<Model<string>> = {}): Model<string> => ({
  id: "model",
  name: "Model",
  api: "uzu-local",
  provider: "uzu",
  baseUrl: "",
  input: ["text"],
  reasoning: true,
  thinkingLevelMap: { minimal: null, low: null, high: null },
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: 0,
  maxTokens: 0,
  ...extra,
});
const defaults = new SamplingParameters(0.7, 20, 0.8, 0.05, 1.1, 64);
const method = (config: ReturnType<typeof replyConfig>) => {
  assert.ok(config.samplingPolicy instanceof SamplingPolicyCustom);
  return config.samplingPolicy.method;
};

test("a request's sampling follows Pi's precedence and keeps only what Uzu takes", () => {
  assert.deepEqual(resolveSampling(model(), {}), {});
  assert.deepEqual(resolveSampling(model(), { temperature: 0.2 }), {
    temperature: 0.2,
  });
  const configured = model({
    samplingParams: { temperature: 1, top_p: 0.95, presence_penalty: 1 },
    samplingParamsByThinkingLevel: {
      off: { temperature: 0.7, top_k: 20 },
      medium: { top_k: 40 },
    },
  });
  assert.deepEqual(resolveSampling(configured, { temperature: 0.2 }), {
    temperature: 0.7,
    top_p: 0.95,
    top_k: 20,
  });
  // "low" is not one of the model's levels; Pi clamps it to the next one up. A null takes a
  // parameter back out, which leaves it to the model's own value.
  assert.deepEqual(
    resolveSampling(configured, {
      reasoning: "low",
      samplingParams: { min_p: 0.1, seed: 7, top_p: null },
    }),
    { temperature: 1, top_k: 40, min_p: 0.1, seed: 7 },
  );
  for (const samplingParams of [
    { temperature: -1 },
    { temperature: "hot" },
    { top_p: Number.NaN },
    { top_k: 1.5 },
    { seed: 2 ** 60 },
  ])
    assert.throws(
      () => resolveSampling(model(), { samplingParams }),
      /Invalid (temperature|top_p|top_k|seed)/,
    );
});

test("what a request leaves out keeps the model's own sampling", () => {
  const untouched = replyConfig(undefined, {}, defaults);
  assert.ok(untouched.samplingPolicy instanceof SamplingPolicyDefault);
  assert.ok(untouched.samplingSeed instanceof SamplingSeedDefault);
  assert.equal(untouched.tokenLimit, null);
  assert.equal(untouched.toolTurnLimit, 0);

  const warmer = method(replyConfig(512, { temperature: 1.2 }, defaults));
  assert.ok(warmer instanceof SamplingMethodStochastic);
  assert.deepEqual(
    [warmer.temperature, warmer.topK, warmer.topP, warmer.minP],
    [1.2, 20, 0.8, 0.05],
  );
  assert.equal(warmer.repetitionPenalty, 1.1);
  assert.equal(warmer.suffixRepetitionLength, 64);
  assert.equal(replyConfig(512, {}, defaults).tokenLimit, 512);

  const narrower = method(
    replyConfig(undefined, { top_p: 0.5, top_k: 5 }, defaults),
  );
  assert.ok(narrower instanceof SamplingMethodStochastic);
  assert.deepEqual(
    [narrower.temperature, narrower.topK, narrower.topP],
    [0.7, 5, 0.5],
  );

  assert.ok(
    method(
      replyConfig(undefined, { temperature: 0, top_p: 0.5 }, defaults),
    ) instanceof SamplingMethodGreedy,
  );
  // A model without sampling defaults samples with what was asked and nothing else.
  const bare = method(replyConfig(undefined, { temperature: 0.4 }, null));
  assert.ok(bare instanceof SamplingMethodStochastic);
  assert.equal(bare.temperature, 0.4);
  assert.equal(bare.topK ?? undefined, undefined);

  const seeded = replyConfig(undefined, { seed: 7 }, defaults);
  assert.ok(seeded.samplingPolicy instanceof SamplingPolicyDefault);
  assert.ok(seeded.samplingSeed instanceof SamplingSeedCustom);
  assert.equal(seeded.samplingSeed.seed, 7);
});
