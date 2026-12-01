import { useHeldTrue } from "@/hooks/use-held-true";
import { useToast } from "@/components/ui/toast/use-toast";
import { useInstalledPickerModels } from "../../hooks/use-picker-models";
import { useChatSessionStore } from "@/stores/use-chat-session-store";
import { isOtherChatGenerating } from "@/features/runtime/runtime-busy";
import type { AttachedFile } from "@/types/files";
import { MAX_FILES_PER_MESSAGE, SUPPORTED_FILE_TYPES } from "@/constants/attachments";
import { isValidFileSize, isValidFileType, processFile } from "../../services/attachment-files";
import { attachmentStorage } from "../../services/attachment-storage";
import { ChatInput } from "./chat-input";

const UNLOCK_HOLD_MS = 300;

type ChatComposerProps = {
  chatId: string;
  isChatStreaming: boolean;
  isLoadingStream: boolean;
  isTitleGeneratingForChat: boolean;
  autoSelectSuppressed: boolean;
  selectedModelId: string;
  hasInstalledModels: boolean;
  draft: string;
  onDraftChange: (draft: string) => void;
  attachedFiles: AttachedFile[];
  canRun: boolean;
  onSendMessage: (message: string) => void;
  onStopResponse: () => void;
  onModelSelect: (modelId: string, modelName: string) => void;
  onFileSelect: (file: AttachedFile) => void;
  onRemoveFile: (fileId: string) => void;
  onOpenModelParams: () => void;
  modelParamsModified: boolean;
  /** Called when a message can't go out because no model is chosen. */
  onMissingModel?: () => void;
};

const ATTACH_ACCEPT = SUPPORTED_FILE_TYPES.text.join(",");
const IMAGE_ACCEPT = SUPPORTED_FILE_TYPES.image.join(",");

export const ChatComposer = ({
  chatId,
  isChatStreaming,
  isLoadingStream,
  isTitleGeneratingForChat,
  autoSelectSuppressed,
  selectedModelId,
  hasInstalledModels,
  draft,
  onDraftChange,
  attachedFiles,
  canRun,
  onSendMessage,
  onStopResponse,
  onModelSelect,
  onFileSelect,
  onRemoveFile,
  onOpenModelParams,
  modelParamsModified,
  onMissingModel,
}: ChatComposerProps) => {
  const toast = useToast();

  const isEjecting = useChatSessionStore((s) => s.isEjecting);
  const otherChatGenerating = useChatSessionStore((s) => isOtherChatGenerating(s, chatId));
  const installedModels = useInstalledPickerModels();

  const blockedMessage =
    !selectedModelId || autoSelectSuppressed
      ? "Select a model to continue"
      : otherChatGenerating
        ? "A response is already generating in another chat."
        : undefined;

  // After an answer the chat is named, but only once the answer has fully finished; for a frame or
  // two in between nothing is running, and the model picker and send button flickered to enabled and
  // back. They now unlock only once they have stayed unlocked for a moment.
  const isLoading = useHeldTrue(isLoadingStream || isTitleGeneratingForChat, UNLOCK_HOLD_MS);
  const isStreaming = useHeldTrue(isChatStreaming || isTitleGeneratingForChat, UNLOCK_HOLD_MS);
  const busy = isStreaming || isLoading || isEjecting;

  const handleAttach = async (files: File[]) => {
    // Several files can arrive in one paste; each is checked against those accepted before it.
    const accepted = [...attachedFiles];
    for (const file of files) {
      if (accepted.length >= MAX_FILES_PER_MESSAGE) {
        toast.warning(`Maximum ${MAX_FILES_PER_MESSAGE} files allowed per message`);
        return;
      }
      if (!isValidFileType(file)) {
        toast.error("Unsupported file type");
        continue;
      }
      if (!isValidFileSize(file, accepted)) {
        toast.error("File too large or exceeds total attachment size limit");
        continue;
      }
      try {
        const processed = await processFile(file);
        accepted.push(processed);
        onFileSelect(processed);
      } catch (error) {
        console.error("Error processing file:", error);
        toast.error("Error processing file");
      }
    }
  };

  const handleRemoveFile = (fileId: string) => {
    // An image's bytes are stored as soon as it is attached.
    attachmentStorage.deleteFiles([fileId]);
    onRemoveFile(fileId);
  };

  return (
    <ChatInput
      value={draft}
      onChange={onDraftChange}
      placeholder="Add message…"
      onSend={({ text }) => {
        if (text) onSendMessage(text);
      }}
      canSend={({ text }) => !!text.trim() && !isLoading && hasInstalledModels && canRun}
      onBlockedSend={({ text, files }) => {
        if (isLoading || !hasInstalledModels) return;
        if (!text.trim()) {
          if (files.length > 0) toast.error("Add a message to send attachments");
          return;
        }
        if (!selectedModelId || autoSelectSuppressed) onMissingModel?.();
        toast.warning(blockedMessage || "Sending is blocked right now");
      }}
      streaming={isStreaming}
      onStop={onStopResponse}
      onAttach={handleAttach}
      attachAccept={ATTACH_ACCEPT}
      imageAccept={IMAGE_ACCEPT}
      files={attachedFiles.map((f) => ({
        id: f.id,
        name: f.name,
        extension: f.extension,
        ...(f.preview ? { preview: f.preview } : {}),
      }))}
      onRemoveFile={handleRemoveFile}
      models={installedModels}
      activeModelId={selectedModelId}
      onModelChange={(id) => {
        const model = installedModels.find((m) => m.id === id);
        if (model) onModelSelect(id, model.name);
      }}
      modelPickerDisabled={busy || otherChatGenerating}
      moreModelsLink={{ href: "/local-models" }}
      {...(selectedModelId ? { onModelSettingsClick: onOpenModelParams } : {})}
      settingsModified={modelParamsModified}
      settingsDisabled={busy}
    />
  );
};
