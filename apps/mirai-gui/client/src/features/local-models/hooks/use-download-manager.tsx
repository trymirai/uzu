import { InlineModelName } from "@/components/model-name";
import { useToast } from "@/components/ui/toast/use-toast";
import type { PlatformModel } from "@/types/models";
import { useCallback } from "react";
import { useModelsStore } from "@/stores/use-models-store";
import { modelDownloadPhases } from "@/types/model-manager";
import { getPlatform } from "@/platform/platform-singleton";

const failureCopy = {
  start: "Couldn't start downloading",
  resume: "Couldn't resume",
} as const;

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e));

export const useDownloadManager = () => {
  const toast = useToast();

  // Starting and resuming are one request; they differ in what the user is told when it fails.
  const begin = useCallback(
    async (model: PlatformModel, action: keyof typeof failureCopy) => {
      try {
        await getPlatform().models.startDownload(model.repoId);
      } catch (e) {
        const error = errorText(e);
        useModelsStore.getState().updateModelState(model.repoId, { phase: modelDownloadPhases.error, error });
        toast.error(
          <>
            {failureCopy[action]} <InlineModelName name={model.name} />
          </>,
          { description: error },
        );
      }
    },
    [toast],
  );

  const handleDownload = useCallback((model: PlatformModel) => begin(model, "start"), [begin]);
  const handleResume = useCallback((model: PlatformModel) => begin(model, "resume"), [begin]);

  const handlePause = useCallback(
    async (model: PlatformModel) => {
      try {
        await getPlatform().models.stopDownload(model.repoId);
      } catch (e) {
        toast.error(
          <>
            Couldn't pause <InlineModelName name={model.name} />
          </>,
          { description: errorText(e) },
        );
      }
    },
    [toast],
  );

  const handleCancel = useCallback(
    async (model: PlatformModel) => {
      try {
        await getPlatform().models.deleteModel(model.repoId);
      } catch (e) {
        const error = errorText(e);
        useModelsStore.getState().updateModelState(model.repoId, { phase: modelDownloadPhases.error, error });
        toast.error(
          <>
            Couldn't cancel <InlineModelName name={model.name} />
          </>,
          { description: error },
        );
      }
    },
    [toast],
  );

  return { handleDownload, handlePause, handleResume, handleCancel };
};
