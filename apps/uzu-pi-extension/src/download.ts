import {
  DownloadPhaseDownloaded,
  DownloadPhaseError,
  DownloadPhaseWaiting,
  type Engine,
  type Model,
} from "@trymirai/uzu";
import { abortable } from "./abort.js";

export async function prepareModel(
  engine: Pick<Engine, "downloader" | "chatModelInfo">,
  model: Model,
  signal?: AbortSignal,
  progress: (message?: string) => void = () => {},
) {
  signal?.throwIfAborted();
  if (model.isDownloadable) {
    const downloader = engine.downloader(model);
    if (!((await downloader.state).phase instanceof DownloadPhaseDownloaded)) {
      signal?.throwIfAborted();
      progress(`Downloading ${model.name}`);
      try {
        // Follow the model before starting, so that no state falls between the two. Startup is
        // awaited before a cancelled request stops the download, so stopping cannot race it.
        const stream = await downloader.progress();
        await downloader.start();
        signal?.throwIfAborted();
        while (true) {
          const update = await abortable(stream.next(), signal);
          if (!update) break;
          if (update.phase instanceof DownloadPhaseError)
            throw new Error(update.phase.message);
          progress(
            update.phase instanceof DownloadPhaseWaiting
              ? `Waiting for another app to release ${model.name}`
              : `Downloading ${model.name}: ${Math.round(update.progress * 100)}%`,
          );
        }
        signal?.throwIfAborted();
        const state = await downloader.state;
        if (state.phase instanceof DownloadPhaseError)
          throw new Error(state.phase.message);
        if (!(state.phase instanceof DownloadPhaseDownloaded))
          throw new Error(`Download did not complete: ${model.name}`);
      } catch (error) {
        await downloader.stop();
        throw error;
      } finally {
        progress();
      }
    }
  }
  signal?.throwIfAborted();
  const info = await engine.chatModelInfo(model);
  signal?.throwIfAborted();
  if (!info) throw new Error(`Unsupported Uzu chat model: ${model.name}`);
  return info;
}
