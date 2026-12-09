import assert from "node:assert/strict";
import { test } from "node:test";
import {
  ChatModelCapabilities,
  ChatModelInfo,
  DownloadPhaseDownloaded,
  DownloadPhaseDownloading,
  DownloadPhaseError,
  DownloadPhaseNotDownloaded,
  DownloadPhaseWaiting,
  DownloadState,
  Model,
  ModelAccessibilityOnDevice,
  ModelSourceRegistry,
  ModelSpecializationChat,
  type DownloaderStream,
} from "@trymirai/uzu";
import { abortable } from "../src/abort.js";
import { prepareModel } from "../src/download.js";

const model = Model.external(
  "test/downloadable",
  "test",
  "Test",
  "uzu",
  "Uzu",
  "1",
  [new ModelSpecializationChat(false)],
  new ModelAccessibilityOnDevice(new ModelSourceRegistry("0".repeat(40))),
);
const info = new ChatModelInfo(
  65536,
  new ChatModelCapabilities(false, false, [], true, true, false),
);

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function fixture() {
  let state = new DownloadState(100, 0, new DownloadPhaseNotDownloaded());
  let updates: DownloadState[] = [];
  const events: string[] = [];
  const progress: (string | undefined)[] = [];
  let start = async () => {};
  let next = async () => updates.shift() ?? null;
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
  const downloader = {
    get state() {
      return Promise.resolve(state);
    },
    async start() {
      events.push("start");
      await start();
      events.push("started");
    },
    async download() {
      throw new Error("unused");
    },
    async stop() {
      events.push("stop");
      if (!(state.phase instanceof DownloadPhaseDownloaded))
        state = new DownloadState(
          100,
          state.downloadedBytes,
          new DownloadPhaseNotDownloaded(),
        );
    },
    async delete() {
      throw new Error("unused");
    },
    async progress() {
      return stream;
    },
  };
  const engine = {
    downloader() {
      return downloader;
    },
    async chatModelInfo() {
      events.push("metadata");
      assert.ok(state.phase instanceof DownloadPhaseDownloaded);
      return info;
    },
  };
  return {
    engine,
    events,
    progress,
    run: (signal?: AbortSignal) =>
      prepareModel(engine, model, signal, (message) => progress.push(message)),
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
  };
}

test("downloads through the library and reads metadata only after completion", async () => {
  const f = fixture();
  f.setUpdates([
    new DownloadState(100, 25, new DownloadPhaseDownloading()),
    new DownloadState(100, 100, new DownloadPhaseDownloaded()),
  ]);
  assert.equal(await f.run(), info);
  assert.deepEqual(f.events, ["start", "started", "metadata"]);
  assert.deepEqual(f.progress, [
    `Downloading ${model.name}`,
    `Downloading ${model.name}: 25%`,
    `Downloading ${model.name}: 100%`,
    undefined,
  ]);
  f.events.length = 0;
  assert.equal(await f.run(), info);
  assert.deepEqual(f.events, ["metadata"]);
});

test("a download that finishes during startup still succeeds with an empty progress stream", async () => {
  const f = fixture();
  f.setStart(async () =>
    f.setState(new DownloadState(100, 100, new DownloadPhaseDownloaded())),
  );
  assert.equal(await f.run(), info);
});

test("failed and stopped downloads never proceed to metadata or inference", async () => {
  for (const failure of [
    new DownloadPhaseError("network failed"),
    // Stopped by someone else: the stream ends on a download that is not there.
    new DownloadPhaseNotDownloaded(),
  ]) {
    const f = fixture();
    f.setUpdates([new DownloadState(100, 25, failure)]);
    await assert.rejects(f.run(), /network failed|Download did not complete/);
    assert.deepEqual(f.events, ["start", "started", "stop"]);
    assert.equal(f.progress.at(-1), undefined);
  }
  const f = fixture();
  f.setStart(async () =>
    f.setState(
      new DownloadState(100, 0, new DownloadPhaseError("startup failed")),
    ),
  );
  await assert.rejects(f.run(), /startup failed/);
});

test("cancellation stops a pending download and a later request continues it", async () => {
  const f = fixture();
  const waiting = deferred<void>();
  const pending = deferred<DownloadState | null>();
  f.setNext(async () => {
    waiting.resolve();
    return pending.promise;
  });
  const controller = new AbortController();
  const request = f.run(controller.signal);
  await waiting.promise;
  controller.abort();
  await assert.rejects(request, { name: "AbortError" });
  assert.deepEqual(f.events, ["start", "started", "stop"]);
  assert.equal(f.progress.at(-1), undefined);
  pending.resolve(null);
  let done = false;
  f.setNext(async () => {
    if (done) return null;
    done = true;
    return new DownloadState(100, 100, new DownloadPhaseDownloaded());
  });
  assert.equal(await f.run(), info);
  assert.deepEqual(f.events, [
    "start",
    "started",
    "stop",
    "start",
    "started",
    "metadata",
  ]);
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
  const request = f.run(controller.signal);
  await starting.promise;
  controller.abort();
  assert.deepEqual(f.events, ["start"]);
  started.resolve();
  await assert.rejects(request, { name: "AbortError" });
  assert.deepEqual(f.events, ["start", "started", "stop"]);
});

test("a model another app is using is waited for, not failed", async () => {
  const f = fixture();
  f.setUpdates([
    new DownloadState(100, 0, new DownloadPhaseWaiting()),
    new DownloadState(100, 50, new DownloadPhaseDownloading()),
    new DownloadState(100, 100, new DownloadPhaseDownloaded()),
  ]);
  assert.equal(await f.run(), info);
  assert.deepEqual(f.events, ["start", "started", "metadata"]);
  assert.equal(
    f.progress[1],
    `Waiting for another app to release ${model.name}`,
  );
});

test("an already cancelled request starts no download and still observes pending rejection", async () => {
  const signal = AbortSignal.abort();
  const f = fixture();
  await assert.rejects(f.run(signal), { name: "AbortError" });
  assert.deepEqual(f.events, []);
  await assert.rejects(
    abortable(Promise.reject(new Error("late failure")), signal),
    { name: "AbortError" },
  );
  await assert.rejects(abortable(Promise.resolve(), signal), {
    name: "AbortError",
  });
});
