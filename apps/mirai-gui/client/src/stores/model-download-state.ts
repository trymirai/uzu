import type { ModelDownloadState } from "@/types/model-manager";

/**
 * The state to hold for a model after `incoming` arrived, whether in a catalog snapshot or as an
 * update. States carry the backend's sequence number, and one that is not newer than the state
 * held is dropped: a snapshot taken before an update can arrive after it.
 */
export const latestDownloadState = (
  current: ModelDownloadState | undefined,
  incoming: ModelDownloadState,
): ModelDownloadState => {
  if (current && incoming.seq <= current.seq) return current;
  // The engine learns a model's size from the network; a state read without one keeps the size already seen.
  return incoming.totalBytes === null && current?.totalBytes
    ? { ...incoming, totalBytes: current.totalBytes }
    : incoming;
};
