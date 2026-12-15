import { listen } from "@tauri-apps/api/event";
import { invoke } from "../shared/invoke";
import type { EngineModel } from "@/types/model-manager";
import type { DownloadStateUpdate, ModelsService } from ".";

// One backend subscription for the app's lifetime, fanned out to listeners.
const listeners = new Set<(update: DownloadStateUpdate) => void>();
const catalogListeners = new Set<() => void>();
let listening: Promise<void> | null = null;

const ensureListening = (): Promise<void> => {
  if (listening) return listening;
  listening = (async () => {
    const stopDownloads = await listen<DownloadStateUpdate>("download-state", ({ payload: update }) => {
      listeners.forEach((listener) => {
        try {
          listener(update);
        } catch (e) {
          // State wiring and toasts are independent; one failing must not starve the other.
          console.error("[downloads] listener failed", { identifier: update.identifier }, e);
        }
      });
    });
    try {
      await listen("models-changed", () => catalogListeners.forEach((listener) => listener()));
    } catch (error) {
      stopDownloads();
      throw error;
    }
  })().catch((error) => {
    listening = null;
    throw error;
  });
  return listening;
};

export const tauriModels: ModelsService = {
  getModels: async () => {
    // Subscribe before taking a snapshot so state updates cannot fall in between.
    await ensureListening();
    return invoke<EngineModel[]>("chat_models_get");
  },

  startDownload: (identifier) => invoke("download_start", { identifier }),
  stopDownload: (identifier) => invoke("download_stop", { identifier }),
  deleteModel: (identifier) => invoke("download_delete", { identifier }),

  onDownloadState: (listener) => {
    listeners.add(listener);
    void ensureListening().catch((error) => console.error("[downloads] subscription failed", error));
    return () => listeners.delete(listener);
  },

  onModelsChanged: (listener) => {
    catalogListeners.add(listener);
    void ensureListening().catch((error) => console.error("[models] subscription failed", error));
    return () => catalogListeners.delete(listener);
  },
};
