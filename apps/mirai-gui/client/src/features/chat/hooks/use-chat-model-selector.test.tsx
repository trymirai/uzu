import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it } from "vitest";
import { useChatStore } from "@/stores/use-chat-store";
import { useModelsStore } from "@/stores/use-models-store";
import { useRuntimeSessionStore } from "@/stores/use-runtime-session-store";
import { modelDownloadPhases, type ModelDownloadPhase } from "@/types/model-manager";
import { ModelKind, type PlatformModel } from "@/types/models";
import { useChatModelSelector } from "./use-chat-model-selector";

const chatDefaults = useChatStore.getState();
const modelsDefaults = useModelsStore.getState();
const runtimeDefaults = useRuntimeSessionStore.getState();
const model: PlatformModel = {
  repoId: "vendor/model",
  name: "Model",
  vendor: "Vendor",
  kind: ModelKind.Text,
  reasoning: { kind: "unsupported" },
  supportsTools: false,
};

beforeEach(() => {
  useChatStore.setState({ ...chatDefaults, lastUsedModel: { modelId: model.repoId, modelName: model.name } }, true);
  useModelsStore.setState(modelsDefaults, true);
  useRuntimeSessionStore.setState(runtimeDefaults, true);
});
afterEach(cleanup);

const loaded = (phase: ModelDownloadPhase | null) =>
  useModelsStore.setState({
    initialized: true,
    hasLoadedModels: true,
    models: phase ? [model] : [],
    modelPhasesById: phase ? { [model.repoId]: phase } : {},
  });

it("keeps the last used model while the models are loading and once it turns out to be downloaded", () => {
  const { result } = renderHook(() => useChatModelSelector({ chatId: "chat" }));
  expect(result.current.currentModelId).toBe(model.repoId);
  expect(result.current.hasAvailableModels).toBe(false);

  act(() => loaded(modelDownloadPhases.downloaded));
  expect(result.current.currentModelId).toBe(model.repoId);
  expect(result.current.hasAvailableModels).toBe(true);
});

it("clears a model the loaded catalog does not list", () => {
  const { result } = renderHook(() => useChatModelSelector({ chatId: "chat" }));
  expect(result.current.currentModelId).toBe(model.repoId);

  act(() => loaded(null));
  expect(result.current.currentModelId).toBeUndefined();
});

it("clears a selected model that turns out not to be downloaded", () => {
  const { result } = renderHook(() => useChatModelSelector({ chatId: "chat" }));
  expect(result.current.currentModelId).toBe(model.repoId);

  act(() => loaded(modelDownloadPhases.notDownloaded));
  expect(result.current.currentModelId).toBeUndefined();
});
