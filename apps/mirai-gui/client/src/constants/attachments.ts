import { isMacPlatform } from "@/utils/platform";

export const SUPPORTED_FILE_TYPES: {
  text: string[];
  image: string[];
} = {
  text: [
    ".txt",
    ".md",
    ".json",
    ".csv",
    ".tsv",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".css",
    ".xml",
    ".yaml",
    ".yml",
  ],
  // The formats the engine decodes; HEIC goes through Apple's decoder.
  image: [
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
    ".tiff",
    ".tif",
    ...(isMacPlatform() ? [".heic", ".heif"] : []),
  ],
};

export const isImageExtension = (extension: string): boolean =>
  SUPPORTED_FILE_TYPES.image.includes(`.${extension.toLowerCase()}`);

export const MAX_SINGLE_FILE_SIZE = 256 * 1024;
export const MAX_TOTAL_ATTACHMENTS_SIZE = 512 * 1024;
export const MAX_IMAGE_SIZE = 20 * 1024 * 1024;
export const MAX_FILES_PER_MESSAGE = 5;
