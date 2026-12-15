import type { EngineModel, ModelDownloadState } from "@/types/model-manager";

export type DownloadStateUpdate = { identifier: string; state: ModelDownloadState };

export type ModelsService = {
  /** Fails while the engine has no catalog; every call makes it try for one again. */
  getModels(): Promise<EngineModel[]>;
  /** Starts a download, or continues one that was stopped. */
  startDownload(identifier: string): Promise<void>;
  /** Stops a download, keeping what it fetched. */
  stopDownload(identifier: string): Promise<void>;
  /** Resolves once the model's files are gone, which waits for whoever is using them. */
  deleteModel(identifier: string): Promise<void>;
  onDownloadState(listener: (update: DownloadStateUpdate) => void): () => void;
  /** The states held may have missed updates; a fresh `getModels` has them all. */
  onModelsChanged(listener: () => void): () => void;
};
