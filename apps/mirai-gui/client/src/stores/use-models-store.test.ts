import { beforeEach, expect, it, vi } from "vitest";
import type { EngineModel, ModelDownloadPhase, ModelDownloadState } from "@/types/model-manager";
import { modelDownloadPhases } from "@/types/model-manager";
import { useModelsStore } from "./use-models-store";

const mocks = vi.hoisted(() => ({ getModels: vi.fn() }));
vi.mock("@/platform/platform-singleton", () => ({ getPlatform: () => ({ models: mocks }) }));

const REPO_ID = "vendor/model";
const defaults = useModelsStore.getState();

const state = (
  phase: ModelDownloadPhase,
  seq: number,
  patch: Partial<ModelDownloadState> = {},
): ModelDownloadState => ({
  phase,
  totalBytes: 100,
  downloadedBytes: 50,
  seq,
  ...patch,
});

const snapshot = (phase: ModelDownloadPhase, seq: number): EngineModel => ({
  identifier: REPO_ID,
  vendor: "Vendor",
  name: "Model",
  reasoning: { kind: "unsupported" },
  supportsTools: false,
  state: state(phase, seq),
});

const update = (phase: ModelDownloadPhase, seq: number, patch: Partial<ModelDownloadState> = {}) =>
  useModelsStore.getState().applyDownloadState({ identifier: REPO_ID, state: state(phase, seq, patch) });

beforeEach(() => {
  vi.clearAllMocks();
  useModelsStore.setState(defaults, true);
});

it("keeps a state update that arrived while the models request was in flight", async () => {
  let resolveModels!: (value: EngineModel[]) => void;
  mocks.getModels.mockImplementation(
    () =>
      new Promise((resolve) => {
        resolveModels = resolve;
      }),
  );
  const fetching = useModelsStore.getState().fetchModels();

  update(modelDownloadPhases.downloaded, 7);
  resolveModels([snapshot(modelDownloadPhases.downloading, 3)]);
  await fetching;

  expect(useModelsStore.getState().modelStatesById[REPO_ID]?.phase).toBe(modelDownloadPhases.downloaded);
});

it("applies a snapshot that is newer than the last update", async () => {
  update(modelDownloadPhases.notDownloaded, 2);
  mocks.getModels.mockResolvedValue([snapshot(modelDownloadPhases.downloaded, 5)]);

  await useModelsStore.getState().fetchModels();

  expect(useModelsStore.getState().modelStatesById[REPO_ID]?.phase).toBe(modelDownloadPhases.downloaded);
});

it("ignores an update older than the state it already holds", () => {
  update(modelDownloadPhases.downloaded, 9);
  update(modelDownloadPhases.notDownloaded, 4);

  expect(useModelsStore.getState().modelStatesById[REPO_ID]?.phase).toBe(modelDownloadPhases.downloaded);
});

it("holds exactly the state of the latest update", () => {
  update(modelDownloadPhases.error, 1, { error: "disk full" });
  update(modelDownloadPhases.downloading, 2, { downloadedBytes: 60 });

  expect(useModelsStore.getState().modelStatesById[REPO_ID]).toEqual(
    state(modelDownloadPhases.downloading, 2, { downloadedBytes: 60 }),
  );
  expect(useModelsStore.getState().modelPhasesById[REPO_ID]).toBe(modelDownloadPhases.downloading);
});

it("takes a model's size from its state", async () => {
  mocks.getModels.mockResolvedValue([snapshot(modelDownloadPhases.notDownloaded, 0)]);
  await useModelsStore.getState().fetchModels();
  expect(useModelsStore.getState().models).toMatchObject([{ repoId: REPO_ID, size: 100 }]);
});

it("refetches after a change is signalled while a snapshot is in flight", async () => {
  let resolveModels!: (value: EngineModel[]) => void;
  mocks.getModels
    .mockImplementationOnce(
      () =>
        new Promise<EngineModel[]>((resolve) => {
          resolveModels = resolve;
        }),
    )
    .mockResolvedValueOnce([snapshot(modelDownloadPhases.downloaded, 2)]);
  const fetching = useModelsStore.getState().fetchModels();
  void useModelsStore.getState().fetchModels();
  void useModelsStore.getState().fetchModels();
  resolveModels([]);
  await fetching;

  expect(mocks.getModels).toHaveBeenCalledTimes(2);
  expect(useModelsStore.getState().models.map((model) => model.repoId)).toEqual([REPO_ID]);
});

it("settles errors and lets the next request try again", async () => {
  mocks.getModels.mockRejectedValueOnce(new Error("Catalog unavailable"));
  await useModelsStore.getState().fetchModels();
  expect(useModelsStore.getState()).toMatchObject({ initialized: true, loading: false, error: "Catalog unavailable" });

  mocks.getModels.mockResolvedValueOnce([]);
  await useModelsStore.getState().fetchModels();
  expect(useModelsStore.getState()).toMatchObject({ hasLoadedModels: true, error: null });
});
