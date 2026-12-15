import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useModelsStore } from "@/stores/use-models-store";
import type { EngineModel } from "@/types/model-manager";
import { modelDownloadPhases } from "@/types/model-manager";
import { markWelcomeSeen } from "@/features/welcome/welcome-seen";
import { Route } from "./index";

const getModels = vi.hoisted(() => vi.fn());
vi.mock("@/platform/platform-singleton", () => ({ getPlatform: () => ({ models: { getModels } }) }));
vi.mock("@/platform/platform-info", () => ({ platformInfo: { isWeb: false } }));
vi.mock("@/components/loader", () => ({ Loader: ({ text }: { text: string }) => <div>{text}</div> }));
vi.mock("@tanstack/react-router", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@tanstack/react-router")>()),
  Navigate: (props: object) => <div data-testid="destination">{JSON.stringify(props)}</div>,
}));

const HomePage = Route.options.component!;
const defaults = useModelsStore.getState();
const model = (phase: EngineModel["state"]["phase"]): EngineModel => ({
  identifier: "vendor/model",
  name: "Shared model",
  vendor: "Vendor",
  reasoning: { kind: "unsupported" },
  supportsTools: false,
  state: { phase, totalBytes: 100, downloadedBytes: 0, seq: 0 },
});
const destination = () => JSON.parse(screen.getByTestId("destination").textContent!);

beforeEach(() => {
  vi.clearAllMocks();
  useModelsStore.setState(defaults, true);
  // These are returning users; the welcome is covered on its own below.
  markWelcomeSeen();
});
afterEach(() => {
  cleanup();
  localStorage.clear();
});

it("opens the welcome first on a new install", () => {
  localStorage.clear();
  render(<HomePage />);
  expect(destination()).toEqual({ to: "/welcome", replace: true });
});

it("waits for the models and opens a new chat when one is downloaded", async () => {
  getModels.mockResolvedValueOnce([model(modelDownloadPhases.downloaded)]);
  render(<HomePage />);
  expect(screen.queryByTestId("destination")).toBeNull();

  await act(() => useModelsStore.getState().fetchModels());
  expect(destination()).toEqual({
    to: "/chat/$chatId",
    params: { chatId: expect.any(String) },
    search: { isNew: true },
    replace: true,
  });
});

it("opens Models when nothing is downloaded, and a new chat once a download finishes", async () => {
  getModels.mockResolvedValueOnce([model(modelDownloadPhases.notDownloaded)]);
  render(<HomePage />);
  await act(() => useModelsStore.getState().fetchModels());
  expect(destination()).toEqual({ to: "/local-models", replace: true });

  act(() =>
    useModelsStore.getState().applyDownloadState({
      identifier: "vendor/model",
      state: { phase: modelDownloadPhases.downloaded, totalBytes: 100, downloadedBytes: 100, seq: 1 },
    }),
  );
  expect(destination().to).toBe("/chat/$chatId");
});

it("opens Models for an empty catalog", async () => {
  getModels.mockResolvedValueOnce([]);
  render(<HomePage />);
  await act(() => useModelsStore.getState().fetchModels());
  expect(destination()).toEqual({ to: "/local-models", replace: true });
});

it("opens Models after the catalog fails to load instead of waiting indefinitely", async () => {
  getModels.mockRejectedValueOnce(new Error("Catalog unavailable"));
  render(<HomePage />);
  await act(() => useModelsStore.getState().fetchModels());
  expect(destination()).toEqual({ to: "/local-models", replace: true });
});
