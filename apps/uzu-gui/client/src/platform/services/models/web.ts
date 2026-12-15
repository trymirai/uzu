import type { ModelsService } from ".";
import { noopUnsubscribe } from "../shared/noop";

const unavailable = () => Promise.reject(new Error("Not available on web"));

export const webModels: ModelsService = {
  getModels: () => Promise.resolve([]),
  startDownload: unavailable,
  stopDownload: unavailable,
  deleteModel: unavailable,
  onDownloadState: noopUnsubscribe,
  onModelsChanged: noopUnsubscribe,
};
