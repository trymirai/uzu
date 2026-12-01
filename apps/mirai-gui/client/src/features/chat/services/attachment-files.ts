import type { AttachedFile } from "@/types/files";
import {
  SUPPORTED_FILE_TYPES,
  MAX_TOTAL_ATTACHMENTS_SIZE,
  MAX_SINGLE_FILE_SIZE,
  MAX_IMAGE_SIZE,
  isImageExtension,
} from "@/constants/attachments";
import { getPlatform } from "@/platform/platform-singleton";
import { attachmentStorage } from "./attachment-storage";

const PREVIEW_SIDE_PX = 128;

const generateFileId = (): string => {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
};

const getFileExtension = (filename: string): string => {
  return filename.split(".").pop()?.toLowerCase() || "";
};

export const getFileNameWithoutExtension = (filename: string): string => {
  const lastDotIndex = filename.lastIndexOf(".");
  return lastDotIndex > 0 ? filename.substring(0, lastDotIndex) : filename;
};

export const isValidFileType = (file: File): boolean => {
  const extension = getFileExtension(file.name);
  return SUPPORTED_FILE_TYPES.text.includes(`.${extension}`) || isImageExtension(extension);
};

export const isValidFileSize = (file: File, currentFiles: AttachedFile[] = []): boolean => {
  if (isImageExtension(getFileExtension(file.name))) return file.size <= MAX_IMAGE_SIZE;
  if (file.size > MAX_SINGLE_FILE_SIZE) return false;
  // Text files are sent inside the prompt, so the total counts only them.
  const currentTotalSize = currentFiles
    .filter((f) => !isImageExtension(f.extension))
    .reduce((sum, f) => sum + f.size, 0);
  const newTotalSize = currentTotalSize + file.size;
  return newTotalSize <= MAX_TOTAL_ATTACHMENTS_SIZE;
};

// A square thumbnail small enough to keep next to the attachment's name.
const createImagePreview = async (file: File): Promise<string | undefined> => {
  try {
    const bitmap = await createImageBitmap(file);
    const canvas = document.createElement("canvas");
    canvas.width = PREVIEW_SIDE_PX;
    canvas.height = PREVIEW_SIDE_PX;
    const context = canvas.getContext("2d");
    if (!context) return undefined;
    const side = Math.min(bitmap.width, bitmap.height);
    // JPEG has no transparency; without a fill, transparent areas would come out black.
    context.fillStyle = "#fff";
    context.fillRect(0, 0, PREVIEW_SIDE_PX, PREVIEW_SIDE_PX);
    context.imageSmoothingQuality = "high";
    context.drawImage(
      bitmap,
      (bitmap.width - side) / 2,
      (bitmap.height - side) / 2,
      side,
      side,
      0,
      0,
      PREVIEW_SIDE_PX,
      PREVIEW_SIDE_PX,
    );
    bitmap.close();
    return canvas.toDataURL("image/jpeg", 0.85);
  } catch {
    // The engine decodes formats the webview may not; such an image is shown as an icon.
    return undefined;
  }
};

const processImage = async (file: File, extension: string): Promise<AttachedFile> => {
  if (file.size > MAX_IMAGE_SIZE) {
    throw new Error("File too large");
  }
  const id = generateFileId();
  await getPlatform().storage.saveAttachment(id, new Uint8Array(await file.arrayBuffer()));
  const preview = await createImagePreview(file);
  const image: AttachedFile = {
    id,
    name: file.name,
    mimeType: file.type,
    size: file.size,
    content: "",
    extension,
    ...(preview ? { preview } : {}),
  };
  // Recorded before the message is sent, so the bytes of an image left in a draft still expire.
  attachmentStorage.saveFile(image);
  return image;
};

export const processFile = async (file: File): Promise<AttachedFile> => {
  const extension = getFileExtension(file.name);
  if (isImageExtension(extension)) {
    return processImage(file, extension);
  }
  if (!SUPPORTED_FILE_TYPES.text.includes(`.${extension}`)) {
    throw new Error("Unsupported file type");
  }
  if (file.size > MAX_SINGLE_FILE_SIZE) {
    throw new Error("File too large");
  }

  const text = await file.text();

  return {
    id: generateFileId(),
    name: file.name,
    mimeType: file.type,
    size: file.size,
    content: text,
    extension,
  };
};
