import type { ReactNode } from "react";

export type ChatInputModel = {
  id: string;
  name: string;
  logo: ReactNode;
};

export type ChatInputFile = {
  id: string;
  name: string;
  extension: string;
  /** Thumbnail URL of an image. */
  preview?: string;
};

export type ChatInputSendPayload = {
  text: string;
  files: ChatInputFile[];
};

export type ChatInputMoreModelsLink = {
  href: string;
  onClick?: () => void;
};

export type ChatInputProps = {
  value: string;
  onChange: (value: string) => void;
  onSend?: (payload: ChatInputSendPayload) => void;
  canSend?: (payload: ChatInputSendPayload) => boolean;
  onBlockedSend?: (payload: ChatInputSendPayload) => void;
  onAttach?: (files: File[]) => void | Promise<void>;
  attachAccept?: string;
  imageAccept?: string;
  placeholder?: string;
  files?: ChatInputFile[];
  onRemoveFile?: (id: string) => void;
  models?: ChatInputModel[];
  activeModelId?: string;
  onModelChange?: (id: string) => void;
  onModelSettingsClick?: () => void;
  moreModelsLink?: ChatInputMoreModelsLink;
  modelPickerDisabled?: boolean;
  streaming?: boolean;
  onStop?: () => void;
  settingsModified?: boolean;
  settingsDisabled?: boolean;
};
