import type { DownloadStateUpdate } from "@/platform/services/models";
import { ModelKind } from "@/types/models";
import { latestDownloadState } from "./model-download-state";
import {
  modelDownloadPhases,
  type ModelDownloadPhase,
  type ModelDownloadState,
  type VendorIcons,
} from "@/types/model-manager";
import { extractFamily } from "@/utils/extract-family";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { PlatformModel } from "@/types/models";
import { useModelParamsStore } from "./use-model-params-store";
import { getPlatform } from "@/platform/platform-singleton";

type ModelsState = {
  models: PlatformModel[];
  loading: boolean;
  /** First fetch settled, success or failure; gates initial spinners. */
  initialized: boolean;
  /** At least one fetch succeeded; gates logic that must trust `models`. */
  hasLoadedModels: boolean;
  /** Why the last fetch failed. The engine has no catalog then, and the next fetch asks it to try again. */
  error: string | null;
  modelStatesById: Record<string, ModelDownloadState>;
  modelPhasesById: Record<string, ModelDownloadPhase>;
  installedAtById: Record<string, number>;
  vendorIconsByName: Record<string, VendorIcons>;
  fetchModels: () => Promise<void>;
  deleteLocalModel: (repoId: string) => Promise<void>;
  getModelState: (repoId: string) => ModelDownloadState | undefined;
  updateModelState: (repoId: string, patch: Partial<ModelDownloadState>) => void;
  applyDownloadState: (update: DownloadStateUpdate) => void;
};

let fetchInFlight: Promise<void> | null = null;
let fetchAgain = false;

export const useModelsStore = create<ModelsState>()(
  persist(
    (set, get) => {
      /** Makes `next` the model's state, noting when it became downloaded or stopped being so. */
      const setModelState = (repoId: string, next: ModelDownloadState) => {
        const prev = get().modelStatesById;
        const prevPhase = prev[repoId]?.phase;
        const nextPhase = next.phase;
        const prevInstalledAt = get().installedAtById;
        const isFreshInstall =
          prevPhase !== modelDownloadPhases.downloaded &&
          nextPhase === modelDownloadPhases.downloaded &&
          prevInstalledAt[repoId] === undefined;
        const justRemoved = nextPhase === modelDownloadPhases.notDownloaded && repoId in prevInstalledAt;
        const installedAtPatch = isFreshInstall
          ? { ...prevInstalledAt, [repoId]: Date.now() }
          : justRemoved
            ? Object.fromEntries(Object.entries(prevInstalledAt).filter(([id]) => id !== repoId))
            : undefined;
        set({
          modelStatesById: { ...prev, [repoId]: next },
          ...(prevPhase !== nextPhase ? { modelPhasesById: { ...get().modelPhasesById, [repoId]: nextPhase } } : {}),
          ...(installedAtPatch ? { installedAtById: installedAtPatch } : {}),
        });
      };

      return {
        models: [],
        loading: false,
        initialized: false,
        hasLoadedModels: false,
        error: null,
        modelStatesById: {},
        modelPhasesById: {},
        installedAtById: {},
        vendorIconsByName: {},

        fetchModels: async () => {
          if (fetchInFlight) {
            fetchAgain = true;
            return fetchInFlight;
          }
          fetchInFlight = (async () => {
            const firstLoad = get().initialized === false;
            set(firstLoad ? { loading: true, error: null } : { error: null });
            do {
              fetchAgain = false;
              try {
                const rawModels = await getPlatform().models.getModels();

                const prevById = get().modelStatesById;
                const prevInstalledAt = get().installedAtById;

                const entries = rawModels.map((m) => ({
                  repoId: m.identifier,
                  mergedState: latestDownloadState(prevById[m.identifier], m.state),
                }));

                const byId: Record<string, ModelDownloadState> = Object.fromEntries(
                  entries.map(({ repoId, mergedState }) => [repoId, mergedState]),
                );
                const phaseById: Record<string, ModelDownloadPhase> = Object.fromEntries(
                  entries.map(({ repoId, mergedState }) => [repoId, mergedState.phase]),
                );

                const now = Date.now();
                const newlyInstalledEntries = entries.flatMap(({ repoId, mergedState }) =>
                  mergedState.phase === modelDownloadPhases.downloaded && prevInstalledAt[repoId] === undefined
                    ? [[repoId, now] as const]
                    : [],
                );
                const installedAt: Record<string, number> =
                  newlyInstalledEntries.length > 0
                    ? { ...prevInstalledAt, ...Object.fromEntries(newlyInstalledEntries) }
                    : prevInstalledAt;

                const mapped: PlatformModel[] = rawModels.map((m, sourceIndex) => {
                  const repoId = m.identifier;
                  const totalBytes = byId[repoId]?.totalBytes ?? 0;
                  const familyName = m.familyName ?? extractFamily(m.name);
                  return {
                    vendor: m.vendor,
                    name: m.name,
                    quantization: m.quantization ?? null,
                    ...(typeof m.quantizationBits === "number" ? { quantizationBits: m.quantizationBits } : {}),
                    repoId,
                    kind: ModelKind.Text,
                    reasoning: m.reasoning,
                    supportsTools: m.supportsTools,
                    ...(m.supportsVision ? { supportsVision: true } : {}),
                    size: totalBytes,
                    ...(typeof m.paramSize === "number" ? { paramSize: m.paramSize } : {}),
                    family: familyName,
                    ...(m.familyIdentifier ? { familyIdentifier: m.familyIdentifier } : {}),
                    sourceIndex,
                  };
                });

                const vendorIconsByName: Record<string, VendorIcons> = Object.fromEntries(
                  rawModels.flatMap((m) => (m.vendorIcons ? [[m.vendor, m.vendorIcons] as const] : [])),
                );

                set({
                  models: mapped,
                  modelStatesById: byId,
                  modelPhasesById: phaseById,
                  installedAtById: installedAt,
                  vendorIconsByName,
                  loading: false,
                  initialized: true,
                  hasLoadedModels: true,
                  error: null,
                });
              } catch (error) {
                set({
                  loading: false,
                  initialized: true,
                  error: error instanceof Error ? error.message : "Failed to fetch models",
                });
              }
            } while (fetchAgain);
          })().finally(() => {
            fetchInFlight = null;
          });
          return fetchInFlight;
        },

        deleteLocalModel: async (repoId: string) => {
          await getPlatform().models.deleteModel(repoId);
          useModelParamsStore.getState().resetParams(repoId);
        },

        getModelState: (repoId: string) => get().modelStatesById[repoId],

        applyDownloadState: ({ identifier, state }) => {
          const current = get().modelStatesById[identifier];
          const latest = latestDownloadState(current, state);
          if (latest !== current) setModelState(identifier, latest);
        },

        updateModelState: (repoId: string, patch: Partial<ModelDownloadState>) => {
          setModelState(repoId, {
            totalBytes: null,
            downloadedBytes: 0,
            phase: modelDownloadPhases.notDownloaded,
            seq: 0,
            ...get().modelStatesById[repoId],
            ...patch,
          });
        },
      };
    },
    {
      name: "mirai-models-store",
      partialize: (state) => ({ installedAtById: state.installedAtById }),
    },
  ),
);
