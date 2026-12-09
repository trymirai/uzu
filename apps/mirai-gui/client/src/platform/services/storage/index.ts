import type { Message } from "@/types/message";

export type ChatMetadata = {
  id: string;
  title: string;
  modelId?: string;
  modelName?: string;
  createdAt: number;
  updatedAt: number;
  messageCount: number;
};

export type ChatData = {
  metadata: ChatMetadata;
  messages: Message[];
};

export type StorageCleanupPreview = {
  dialogs: { count: number; sizeBytes: number };
  models: { count: number; sizeBytes: number };
  logs: { sizeBytes: number };
};

/** Thrown by appendMessage when the chat is gone from storage; callers recreate it. */
export class ChatNotFoundError extends Error {
  constructor(chatId: string) {
    super(`Chat ${chatId} not found`);
    this.name = "ChatNotFoundError";
  }
}

export type StorageService = {
  listChats(): Promise<ChatMetadata[]>;
  loadChat(chatId: string): Promise<ChatData | null>;
  createOrReplaceChat(chat: ChatData): Promise<void>;
  appendMessage(chatId: string, message: Message): Promise<void>;
  updateStoredMessage(chatId: string, messageId: string, patch: Partial<Message>): Promise<void>;
  /** Edits a user message and removes all later messages in one stored update. */
  editUserMessage(chatId: string, messageId: string, text: string): Promise<ChatData>;
  removeMessage(chatId: string, messageId: string): Promise<void>;
  /** Returns whether the title was saved; with `expectedTitle`, the stored title must still match. */
  updateChatTitle(chatId: string, title: string, expectedTitle?: string): Promise<boolean>;
  deleteChat(chatId: string): Promise<void>;
  exportAllChatsZip(): Promise<Uint8Array | null>;

  /** Keeps an image attachment's bytes under its id; a run reads them from there. */
  saveAttachment(id: string, data: Uint8Array): Promise<void>;
  deleteAttachments(ids: string[]): Promise<void>;

  saveBinaryFile(absolutePath: string, data: Uint8Array): Promise<boolean>;
  saveGlobalInstructions(content: string): Promise<void>;
  loadGlobalInstructions(): Promise<string | null>;
  previewCleanup(skipModelIdentifiers?: string[]): Promise<StorageCleanupPreview>;
  executeCleanup(
    categories: string[],
    skipModelIdentifiers?: string[],
  ): Promise<{ executed: string[]; modelsSkipped: string[] }>;
};
