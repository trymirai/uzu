import { InlineModelName } from "@/components/model-name";
import { useToast } from "@/components/ui/toast/use-toast";
import { getPlatform } from "@/platform/platform-singleton";
import { navigationRequestTypes } from "@/platform/platform-client";
import { useModelsStore } from "@/stores/use-models-store";
import { modelDownloadPhases, type ModelDownloadPhase } from "@/types/model-manager";
import { useEffect } from "react";

const isAppFocused = (): boolean => document.visibilityState === "visible" && document.hasFocus();

const modelName = (identifier: string): string =>
  useModelsStore.getState().models.find((model) => model.repoId === identifier)?.name ?? identifier;

const openChatForModel = (identifier: string): void => {
  window.dispatchEvent(new CustomEvent(navigationRequestTypes.openChatForModel, { detail: { identifier } }));
};

export const useGlobalDownloadToasts = (): void => {
  const toast = useToast();

  useEffect(() => {
    // A toast marks a model entering a phase. The first state seen for a model only says where it stood.
    const phases = new Map<string, ModelDownloadPhase>();
    return getPlatform().models.onDownloadState(({ identifier, state }) => {
      const previous = phases.get(identifier);
      phases.set(identifier, state.phase);
      if (previous === undefined || previous === state.phase) return;
      // The backend raises a system notification when the window is out of sight.
      if (!isAppFocused()) return;
      const name = modelName(identifier);
      switch (state.phase) {
        case modelDownloadPhases.downloaded:
          toast.success(
            <>
              <InlineModelName name={name} /> is ready
            </>,
            { onClick: () => openChatForModel(identifier) },
          );
          return;
        case modelDownloadPhases.error:
          toast.error(
            <>
              Couldn't download <InlineModelName name={name} />
            </>,
            { description: state.error },
          );
          return;
        case modelDownloadPhases.waiting:
          toast.info(
            <>
              <InlineModelName name={name} /> is in use by another app
            </>,
            { description: "This continues once the other app lets go of the model." },
          );
          return;
      }
    });
  }, [toast]);
};
