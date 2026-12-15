export type AttachedFile = {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  content: string;
  extension: string;
  /** Thumbnail data URL of an image. The image's bytes are kept by the platform storage under `id`. */
  preview?: string;
};
