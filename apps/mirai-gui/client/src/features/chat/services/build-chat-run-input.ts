import type { Message } from "@/types/message";
import { Roles, type NonSystemRole } from "../types";
import type { AttachedFile } from "@/types/files";
import { attachmentStorage } from "./attachment-storage";
import {
  formatMessageWithAttachments,
  getImageIds,
  normalizeMessagesForRun,
  type ChatRunMessage,
} from "./message-format";

type UserContent = {
  content: string;
  imageIds?: string[];
};

type HistoryMessage = UserContent & {
  role: NonSystemRole;
  reasoningContent?: string;
};

// Text files travel inside the prompt; images go by id, and only to a model that can read them.
const userContent = (text: string, files: AttachedFile[], supportsVision: boolean): UserContent => {
  const imageIds = supportsVision ? getImageIds(files) : [];
  return {
    content: formatMessageWithAttachments(text, files),
    ...(imageIds.length > 0 ? { imageIds } : {}),
  };
};

const projectHistoryMessage = (m: Message, supportsVision: boolean): HistoryMessage => {
  const hasVersions = Array.isArray(m.versions) && (m.versions?.length ?? 0) > 0;
  const activeVersion = hasVersions ? m.versions?.[m.currentVersionIndex ?? (m.versions?.length ?? 1) - 1] : undefined;
  const parsed = hasVersions ? activeVersion?.output?.text?.parsed : m.output?.text?.parsed;
  const text = hasVersions ? (activeVersion?.text ?? m.text) : m.text;
  // History stores attachment ids separately, so reconstruct the content sent to the model.
  const content =
    m.sender === Roles.User && m.attachmentIds?.length
      ? userContent(text, attachmentStorage.getFiles(m.attachmentIds), supportsVision)
      : { content: text };
  return {
    role: m.sender,
    ...content,
    ...(m.sender === Roles.Assistant && parsed?.chainOfThought ? { reasoningContent: parsed.chainOfThought } : {}),
  };
};

type BuildChatRunInputParams = {
  history: Message[];
  prompt: string;
  attachments: AttachedFile[];
  supportsVision: boolean;
  globalInstructions?: string | null;
};

type BuildChatRunInputResult = {
  messages: ChatRunMessage[];
};

export const buildChatRunInput = (params: BuildChatRunInputParams): BuildChatRunInputResult => {
  const { history, prompt, attachments, supportsVision, globalInstructions } = params;

  const historyMessages = history
    .map((m) => projectHistoryMessage(m, supportsVision))
    .filter((m) => !(m.role === Roles.Assistant && m.content.trim().length === 0));

  const base: ChatRunMessage[] = globalInstructions?.trim()
    ? [{ role: Roles.System, content: globalInstructions }, ...historyMessages]
    : historyMessages;

  const preNormalized: ChatRunMessage[] = [
    ...base,
    { role: Roles.User, ...userContent(prompt, attachments, supportsVision) },
  ];
  const messages = normalizeMessagesForRun(preNormalized);

  return { messages };
};
