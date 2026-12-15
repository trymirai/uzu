import { describe, expect, it } from "vitest";
import { modelDownloadPhases as phases, type ModelDownloadState } from "@/types/model-manager";
import { latestDownloadState } from "./model-download-state";

const state = (patch: Partial<ModelDownloadState>): ModelDownloadState => ({
  phase: phases.downloading,
  totalBytes: 4096,
  downloadedBytes: 1024,
  seq: 5,
  ...patch,
});

describe("latestDownloadState", () => {
  it("takes the first state it sees for a model", () => {
    const incoming = state({ seq: 0 });
    expect(latestDownloadState(undefined, incoming)).toBe(incoming);
  });

  it("replaces the state held with a newer one, whatever either says", () => {
    const failed = state({ phase: phases.error, error: "disk full" });
    const retried = state({ seq: 6, downloadedBytes: 1024 });
    expect(latestDownloadState(failed, retried)).toBe(retried);
    const stopped = state({ seq: 7, phase: phases.notDownloaded });
    expect(latestDownloadState(retried, stopped)).toBe(stopped);
  });

  it("drops a state that is not newer than the one held", () => {
    const current = state({ phase: phases.downloaded, downloadedBytes: 4096 });
    expect(latestDownloadState(current, state({ seq: 4 }))).toBe(current);
    expect(latestDownloadState(current, state({ seq: 5 }))).toBe(current);
  });

  it("keeps the known size when a newer state has none", () => {
    expect(latestDownloadState(state({}), state({ seq: 6, totalBytes: null }))).toEqual(state({ seq: 6 }));
    expect(latestDownloadState(undefined, state({ totalBytes: null })).totalBytes).toBeNull();
  });
});
