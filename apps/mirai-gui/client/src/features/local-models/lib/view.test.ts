import { describe, expect, it } from "vitest";
import { ModelKind, type PlatformModel } from "@/types/models";
import { modelDownloadPhases } from "@/types/model-manager";
import { buildFamilyDetailView, toModelCardState } from "./view";

const model = (repoId: string, size: number): PlatformModel => ({
  repoId,
  kind: ModelKind.Text,
  name: repoId,
  vendor: "Alibaba",
  reasoning: { kind: "unsupported" },
  supportsTools: true,
  size,
  familyIdentifier: "qwen3.8",
});

describe("buildFamilyDetailView", () => {
  // The API's order for Qwen3.8 27B: the recommended checkpoint first, not the smallest.
  const catalog = [
    model("trymirai/Qwen3.8-27B-M", 15.7e9),
    model("trymirai/Qwen3.8-27B-S", 9.9e9),
    model("trymirai/Qwen3.8-27B-XS", 7.2e9),
    model("trymirai/Qwen3.8-27B-L", 28.9e9),
  ];

  it("keeps each family in the catalog's order instead of sorting by size", () => {
    const view = buildFamilyDetailView({
      models: catalog,
      modelPhasesById: {},
      familyIdentifier: "qwen3.8",
      searchLower: "",
    });
    expect(view.available.map((m) => m.repoId)).toEqual(catalog.map((m) => m.repoId));
  });

  it("keeps that order within Downloaded and Available", () => {
    const view = buildFamilyDetailView({
      models: catalog,
      modelPhasesById: {
        "trymirai/Qwen3.8-27B-L": modelDownloadPhases.downloaded,
        "trymirai/Qwen3.8-27B-S": modelDownloadPhases.downloaded,
      },
      familyIdentifier: "qwen3.8",
      searchLower: "",
    });
    expect(view.installed.map((m) => m.repoId)).toEqual(["trymirai/Qwen3.8-27B-S", "trymirai/Qwen3.8-27B-L"]);
    expect(view.available.map((m) => m.repoId)).toEqual(["trymirai/Qwen3.8-27B-M", "trymirai/Qwen3.8-27B-XS"]);
  });
});

describe("toModelCardState", () => {
  const state = (phase: (typeof modelDownloadPhases)[keyof typeof modelDownloadPhases], downloadedBytes: number) => ({
    phase,
    totalBytes: 200,
    downloadedBytes,
    seq: 0,
  });

  it("shows a stopped download with data as paused and one without as available", () => {
    expect(toModelCardState(state(modelDownloadPhases.notDownloaded, 50))).toEqual({ status: "paused", progress: 25 });
    expect(toModelCardState(state(modelDownloadPhases.notDownloaded, 0))).toEqual({ status: "available" });
    expect(toModelCardState(undefined)).toEqual({ status: "available" });
  });

  it("shows a download that waits for another app as under way", () => {
    expect(toModelCardState(state(modelDownloadPhases.waiting, 50))).toEqual({ status: "downloading", progress: 25 });
    expect(toModelCardState(state(modelDownloadPhases.downloading, 100))).toEqual({
      status: "downloading",
      progress: 50,
    });
  });

  it("keeps the progress of a failed download and none for an unknown size", () => {
    expect(toModelCardState(state(modelDownloadPhases.error, 50))).toEqual({ status: "error", progress: 25 });
    expect(toModelCardState({ ...state(modelDownloadPhases.error, 0), totalBytes: null })).toEqual({ status: "error" });
    expect(toModelCardState(state(modelDownloadPhases.downloaded, 200))).toEqual({ status: "downloaded" });
  });
});
