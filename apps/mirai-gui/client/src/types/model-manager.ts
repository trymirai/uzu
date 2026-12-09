import type { ReasoningSupport } from "./sampling";

/** Where a model's files stand, as the engine reports it. */
export const modelDownloadPhases = {
  notDownloaded: "notDownloaded",
  /** Another app is using the model's files; the download or deletion goes on once it lets go. */
  waiting: "waiting",
  downloading: "downloading",
  downloaded: "downloaded",
  /** The last attempt failed. What it fetched is kept and the next attempt continues from it. */
  error: "error",
} as const;

export type ModelDownloadPhase = (typeof modelDownloadPhases)[keyof typeof modelDownloadPhases];

export type ModelDownloadState = {
  phase: ModelDownloadPhase;
  /** Null until the engine knows the model's files. */
  totalBytes: number | null;
  /** How much of the model is on disk. A download that is not running keeps what it fetched. */
  downloadedBytes: number;
  error?: string;
  // Orders the states the backend sends for a model; an older one never replaces a newer one.
  seq: number;
};

/** A download that was started and is not running: it has data and is neither active nor done. */
export const isPausedDownload = (state: ModelDownloadState | undefined): boolean =>
  state?.phase === modelDownloadPhases.notDownloaded && state.downloadedBytes > 0;

export type VendorIcons = { light: string; dark: string };

export type EngineModel = {
  /** The repository of a downloadable model; the directory name of one served from a local path. */
  identifier: string;
  vendor: string;
  vendorIcons?: VendorIcons;
  name: string;
  familyIdentifier?: string;
  familyName?: string;
  paramSize?: number;
  reasoning: ReasoningSupport;
  supportsTools: boolean;
  supportsVision?: boolean;
  quantization?: string | null;
  quantizationBits?: number;
  state: ModelDownloadState;
};
