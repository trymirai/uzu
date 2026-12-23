import assert from "node:assert/strict";
import { test } from "node:test";
import {
  DownloadPhaseDownloaded,
  DownloadPhaseDownloading,
  DownloadPhaseError,
  DownloadPhaseNotDownloaded,
  DownloadPhaseWaiting,
  DownloadState,
  Model,
  ModelAccessibilityOnDevice,
  ModelSourceFilesystem,
  ModelSourceRegistry,
  ModelSpecializationChat,
  RegistryProvider,
  type Downloader,
  type DownloaderStream,
} from "@trymirai/uzu";
import { abortable } from "../src/abort.js";
import {
  describeWork,
  Downloads,
  ensureDownloaded,
  type Settled,
} from "../src/download.js";

const model = Model.external(
  "test/downloadable",
  "test",
  "Test",
  "uzu",
  "Uzu",
  "1",
  [new ModelSpecializationChat(false)],
  new ModelAccessibilityOnDevice(
    new ModelSourceRegistry("0".repeat(40), RegistryProvider.HuggingFace),
  ),
);
const GB = 1e9;
const at = (
  bytes: number,
  phase:
    | DownloadPhaseNotDownloaded
    | DownloadPhaseWaiting
    | DownloadPhaseDownloading
    | DownloadPhaseDownloaded
    | DownloadPhaseError,
) => new DownloadState(20 * GB, bytes * GB, phase);

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function fixture() {
  let state = at(0, new DownloadPhaseNotDownloaded());
  let updates: DownloadState[] = [];
  const events: string[] = [];
  let start = async () => {};
  let next = async () => updates.shift() ?? null;
  let remove = async () => {};
  const stream: DownloaderStream = {
    async next() {
      const update = await next();
      if (update) state = update;
      return update;
    },
    async *[Symbol.asyncIterator]() {
      let update;
      while ((update = await this.next()) !== null) yield update;
    },
  };
  const downloader: Downloader = {
    get state() {
      return Promise.resolve(state);
    },
    async start() {
      throw new Error("unused");
    },
    async download() {
      throw new Error("unused");
    },
    async stop() {
      events.push("stop");
      if (!state.isDownloaded)
        state = at(
          state.downloadedBytes / GB,
          new DownloadPhaseNotDownloaded(),
        );
    },
    async delete() {
      events.push("delete");
      await remove();
      state = at(0, new DownloadPhaseNotDownloaded());
    },
    async verify() {
      throw new Error("unused");
    },
    async progress() {
      throw new Error("unused");
    },
  };
  const downloads = new Downloads(async () => ({
    async download() {
      events.push("start");
      await start();
      events.push("started");
      return stream;
    },
    downloader: () => downloader,
  }));
  const active: string[][] = [];
  const settled: Settled[] = [];
  downloads.subscribe((end) => {
    active.push(downloads.active.map(describeWork));
    if (end) settled.push(end);
  });
  const announced: DownloadState[] = [];
  return {
    downloads,
    events,
    active,
    settled,
    announced,
    request: (signal?: AbortSignal) =>
      ensureDownloaded(downloads, model, signal, (before) =>
        announced.push(before),
      ),
    setState(value: DownloadState) {
      state = value;
    },
    setUpdates(value: DownloadState[]) {
      updates = value;
    },
    setStart(value: typeof start) {
      start = value;
    },
    setNext(value: typeof next) {
      next = value;
    },
    setRemove(value: typeof remove) {
      remove = value;
    },
  };
}

test("a request downloads a missing model once, announces it, and shows how far it is", async () => {
  const f = fixture();
  f.setUpdates([
    at(5, new DownloadPhaseDownloading()),
    at(20, new DownloadPhaseDownloaded()),
  ]);
  await f.request();
  assert.deepEqual(f.events, ["start", "started"]);
  assert.equal(f.announced.length, 1);
  assert.deepEqual(f.active, [
    [`Downloading ${model.name}: 25% (5.0 GB of 20.0 GB)`],
    [`Downloading ${model.name}: 100% (20.0 GB of 20.0 GB)`],
    [],
  ]);
  assert.equal(f.settled.length, 1);
  assert.equal(f.settled[0]?.state?.isDownloaded, true);
  assert.equal(f.settled[0]?.requested, false);
  // What is on disk is neither downloaded nor announced again.
  await f.request();
  assert.deepEqual(f.events, ["start", "started"]);
  assert.equal(f.announced.length, 1);
});

test("a directory the user keeps is never downloaded", async () => {
  const f = fixture();
  await ensureDownloaded(
    f.downloads,
    Model.external(
      "local",
      "local",
      "Local",
      "uzu",
      "Uzu",
      "1",
      [new ModelSpecializationChat(false)],
      new ModelAccessibilityOnDevice(
        new ModelSourceFilesystem("/models/local"),
      ),
    ),
  );
  assert.deepEqual(f.events, []);
});

test("a download that finishes during startup still succeeds with an empty progress stream", async () => {
  const f = fixture();
  f.setStart(async () => f.setState(at(20, new DownloadPhaseDownloaded())));
  await f.request();
});

test("a failed or stopped download fails the request that waited for it", async () => {
  const failed = fixture();
  failed.setUpdates([at(5, new DownloadPhaseError("network failed"))]);
  await assert.rejects(failed.request(), /failed: network failed/);
  // Stopped by someone else: the stream ends on a download that is not there.
  const stopped = fixture();
  stopped.setUpdates([at(5, new DownloadPhaseNotDownloaded())]);
  await assert.rejects(stopped.request(), /was stopped/);
  const unstartable = fixture();
  unstartable.setStart(async () => {
    throw new Error("storage is disabled");
  });
  await assert.rejects(unstartable.request(), /storage is disabled/);
  assert.equal(unstartable.settled.length, 1);
  assert.match(String(unstartable.settled[0]?.error), /storage is disabled/);
  assert.equal(unstartable.downloads.isDownloading(model), false);
});

test("cancelling the request that began a download stops it, and a later request continues it", async () => {
  const f = fixture();
  const waiting = deferred<void>();
  const pending = deferred<DownloadState | null>();
  f.setNext(async () => {
    waiting.resolve();
    return pending.promise;
  });
  const controller = new AbortController();
  const request = f.request(controller.signal);
  await waiting.promise;
  controller.abort();
  await assert.rejects(request, { name: "AbortError" });
  assert.deepEqual(f.events, ["start", "started", "stop"]);
  // The engine ends the stream of a download it stopped.
  pending.resolve(null);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(f.downloads.isDownloading(model), false);
  f.setNext(async () => {
    const update = at(20, new DownloadPhaseDownloaded());
    f.setNext(async () => null);
    return update;
  });
  await f.request();
  assert.deepEqual(f.events, ["start", "started", "stop", "start", "started"]);
});

test("cancellation waits for startup before stopping, so a late start cannot revive a cancelled download", async () => {
  const f = fixture();
  const starting = deferred<void>();
  const started = deferred<void>();
  f.setStart(async () => {
    starting.resolve();
    await started.promise;
  });
  const controller = new AbortController();
  const request = f.request(controller.signal);
  await starting.promise;
  controller.abort();
  assert.deepEqual(f.events, ["start"]);
  started.resolve();
  await assert.rejects(request, { name: "AbortError" });
  assert.deepEqual(f.events, ["start", "started", "stop"]);
});

test("a download asked for by name outlives the requests that wait for it", async () => {
  const f = fixture();
  const pending = deferred<DownloadState | null>();
  f.setNext(() => pending.promise);
  const asked = f.downloads.download(model, true);
  const controller = new AbortController();
  const request = f.request(controller.signal);
  await new Promise((resolve) => setImmediate(resolve));
  controller.abort();
  await assert.rejects(request, { name: "AbortError" });
  // The request neither began the download nor announced it, and its cancellation leaves it be.
  assert.deepEqual(f.events, ["start", "started"]);
  assert.deepEqual(f.announced, []);
  assert.equal(f.downloads.isDownloading(model), true);
  f.setNext(async () => null);
  pending.resolve(at(20, new DownloadPhaseDownloaded()));
  assert.equal((await asked).isDownloaded, true);
  assert.equal(f.settled[0]?.requested, true);
  assert.equal(f.downloads.isRequested(model), false);
});

test("asking by name for a download a request began keeps it running when the request is cancelled", async () => {
  const f = fixture();
  const waiting = deferred<void>();
  const pending = deferred<DownloadState | null>();
  f.setNext(async () => {
    waiting.resolve();
    return pending.promise;
  });
  const controller = new AbortController();
  const request = f.request(controller.signal);
  await waiting.promise;
  const asked = f.downloads.download(model, true);
  controller.abort();
  await assert.rejects(request, { name: "AbortError" });
  assert.deepEqual(f.events, ["start", "started"]);
  f.setNext(async () => null);
  pending.resolve(at(20, new DownloadPhaseDownloaded()));
  assert.equal((await asked).isDownloaded, true);
});

test("a model another app is using is waited for, not failed", async () => {
  const f = fixture();
  f.setUpdates([
    at(0, new DownloadPhaseWaiting()),
    at(10, new DownloadPhaseDownloading()),
    at(20, new DownloadPhaseDownloaded()),
  ]);
  await f.request();
  assert.deepEqual(f.active[0], [
    `Waiting for another app to release ${model.name}`,
  ]);
});

test("deleting stops the model's download first and is shown until the files are gone", async () => {
  const f = fixture();
  const removing = deferred<void>();
  f.setRemove(() => removing.promise);
  f.setState(at(20, new DownloadPhaseDownloaded()));
  const deleted = f.downloads.delete(model);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(f.active.at(-1), [`Deleting ${model.name}`]);
  removing.resolve();
  await deleted;
  assert.deepEqual(f.active.at(-1), []);
  assert.equal(f.settled.at(-1)?.state?.isDownloaded, false);
  f.setRemove(async () => {
    throw new Error("in use");
  });
  await assert.rejects(f.downloads.delete(model), /in use/);
  assert.match(String(f.settled.at(-1)?.error), /in use/);
  assert.deepEqual(f.downloads.active, []);
});

test("a model being deleted is given up by its users first and takes no new ones", async () => {
  const f = fixture();
  f.setState(at(20, new DownloadPhaseDownloaded()));
  const letting = deferred<void>();
  const deleted = f.downloads.delete(model, () => {
    f.events.push("let go");
    return letting.promise;
  });
  // From the moment it is asked for: the engine would wait for whoever started using the model now.
  assert.equal(f.downloads.isDeleting(model), true);
  await assert.rejects(f.request(), /is being deleted/);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(f.events, ["let go"]);
  letting.resolve();
  await deleted;
  assert.deepEqual(f.events, ["let go", "delete"]);
  assert.equal(f.downloads.isDeleting(model), false);
});

test("an already cancelled request starts no download and still observes pending rejection", async () => {
  const signal = AbortSignal.abort();
  const f = fixture();
  await assert.rejects(f.request(signal), { name: "AbortError" });
  assert.deepEqual(f.events, []);
  await assert.rejects(
    abortable(Promise.reject(new Error("late failure")), signal),
    { name: "AbortError" },
  );
  await assert.rejects(abortable(Promise.resolve(), signal), {
    name: "AbortError",
  });
});
