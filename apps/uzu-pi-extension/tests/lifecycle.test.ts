import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { cleanupSessionResources } from "@earendil-works/pi-ai";
import {
  DownloadPhaseDownloaded,
  DownloadPhaseDownloading,
  DownloadState,
} from "@trymirai/uzu";
import { STATS_ENTRY_TYPE } from "../src/stats.js";
import {
  GB,
  hello,
  idle,
  instance,
  local,
  machine,
  other,
  remote,
} from "./support.js";

test("starting Pi does not wake the engine: the saved model list stands in until the engine lists its own", async (t) => {
  const m = machine();
  const first = await instance(t, m);
  assert.equal(first.registrations, 1);
  assert.deepEqual(first.provider.getModels(), []);
  // The first run has nothing saved, so even Pi's offline pass asks the engine.
  await first.refresh(false);
  assert.equal(m.counts.engines, 1);
  assert.deepEqual(
    first.provider.getModels().map((model) => model.name),
    [local.name, `${remote.name} (not downloaded)`],
  );
  assert.deepEqual(first.stored, first.provider.getModels());

  // A later process starts from what the first one saved.
  const later = machine();
  const second = await instance(t, later);
  second.setStored(first.stored!);
  await second.refresh(false);
  assert.equal(later.counts.engines, 0);
  assert.deepEqual(second.provider.getModels(), first.stored);
  later.states.set(
    remote.identifier,
    new DownloadState(20 * GB, 20 * GB, new DownloadPhaseDownloaded()),
  );
  await second.refresh(true);
  assert.equal(later.counts.engines, 1);
  assert.equal(second.model(remote.identifier).name, remote.name);
  assert.equal(second.model(remote.identifier).contextWindow, 65536);
  assert.deepEqual(second.stored, second.provider.getModels());
  // Once the engine has listed its models, asking it again costs nothing and is always done.
  later.setModels([local]);
  await second.refresh(false);
  assert.deepEqual(
    second.provider.getModels().map((model) => model.id),
    [local.identifier],
  );
  // Every session of the process sees the same list without asking again.
  const third = await instance(t, later, "third");
  assert.deepEqual(third.provider.getModels(), second.provider.getModels());
});

test("a session's model loads while the user types and follows the selection, without downloading anything", async (t) => {
  const m = machine();
  const f = await instance(t, m);
  await f.refresh(true);
  await f.start(f.model(local.identifier));
  assert.equal(m.runtime.cache.resident, local.identifier);
  assert.deepEqual(f.statuses, [`<dim>Loading ${local.name}</dim>`, undefined]);
  // The first request finds the model loaded.
  await f.provider
    .streamSimple(f.model(local.identifier), hello(), { sessionId: "session" })
    .result();
  assert.equal(m.counts.loads, 1);

  await f.select(other, f.model(local.identifier));
  assert.equal(m.runtime.cache.resident, undefined);
  await f.select(f.model(remote.identifier), other);
  assert.equal(m.runtime.cache.resident, undefined);
  assert.equal(m.runtime.downloads.isDownloading(remote), false);
  await f.select(f.model(local.identifier), f.model(remote.identifier));
  assert.equal(m.runtime.cache.resident, local.identifier);
  assert.equal(m.counts.loads, 2);
});

test("a replaced session hands its model to the next one; quitting lets go and stops downloads", async (t) => {
  const m = machine();
  const first = await instance(t, m, "first");
  await first.refresh(true);
  const model = first.model(local.identifier);
  await first.start(model);
  for (const reason of ["new", "resume", "fork"]) {
    await first.shutdown(reason);
    assert.equal(m.runtime.cache.resident, local.identifier, reason);
    // Pi disposes of the old session after telling the extension, which must change nothing.
    cleanupSessionResources("first");
    await idle();
    assert.equal(m.runtime.cache.resident, local.identifier, reason);
    await first.start(model, reason);
  }
  assert.equal(m.counts.loads, 1);
  assert.equal(m.counts.stops, 0);

  // A successor that does not use the model it inherits lets it go.
  await first.shutdown("new");
  const second = await instance(t, m, "second");
  await second.start(other, "new");
  assert.equal(m.runtime.cache.resident, undefined);
  await second.select(model, other);
  assert.equal(m.counts.loads, 2);

  await second.shutdown("quit");
  assert.equal(m.runtime.cache.resident, undefined);
  assert.deepEqual([m.counts.stops, m.counts.retired], [1, 1]);
  // Nothing of an ended session stays behind to act on a later one's disposal.
  cleanupSessionResources("first");
  cleanupSessionResources("second");
  await idle();
  assert.deepEqual([m.counts.stops, m.counts.retired], [1, 1]);
});

test("a host that only disposes of a session ends it, and reloading ends it like quitting", async (t) => {
  for (const ending of ["dispose", "reload"]) {
    const m = machine();
    const f = await instance(t, m);
    await f.refresh(true);
    await f.start(f.model(local.identifier));
    cleanupSessionResources("unrelated");
    await idle();
    assert.equal(m.runtime.cache.resident, local.identifier);
    if (ending === "dispose") cleanupSessionResources("session");
    else await f.shutdown("reload");
    await idle();
    assert.equal(m.runtime.cache.resident, undefined, ending);
    assert.deepEqual([m.counts.stops, m.counts.retired], [1, 1], ending);
  }
});

test("quitting waits for a download that is still starting, so that it is stopped too", async (t) => {
  const m = machine();
  const f = await instance(t, m);
  await f.refresh(true);
  await f.start(other);
  const startDownload = m.holdDownloadStart();
  let arrive!: (state: null) => void;
  m.setProgress([
    new Promise((resolve) => {
      arrive = resolve;
    }),
  ]);
  await f.run(`model download ${remote.identifier}`);
  const quit = f.shutdown("quit");
  await idle();
  // Stopping now would miss the download, which would then start and run on unattended.
  assert.deepEqual(m.transfers, []);
  startDownload();
  await quit;
  assert.deepEqual(m.transfers, ["start", "stop all"]);
  arrive(null);
});

test("another session of the same process keeps the model when one of them quits", async (t) => {
  const m = machine();
  const first = await instance(t, m, "first");
  await first.refresh(true);
  const second = await instance(t, m, "second");
  await first.start(first.model(local.identifier));
  await second.start(second.model(local.identifier));
  await first.shutdown("quit");
  assert.equal(m.runtime.cache.resident, local.identifier);
  assert.equal(m.counts.stops, 0);
  await second.shutdown("quit");
  assert.equal(m.runtime.cache.resident, undefined);
  assert.equal(m.counts.stops, 1);
});

test("the first request for a model that is not on disk downloads it and says how to do so ahead of time", async (t) => {
  const m = machine();
  const f = await instance(t, m);
  await f.refresh(true);
  const pending = f.model(remote.identifier);
  assert.equal(pending.contextWindow, 0);
  await f.start(pending);
  assert.equal(m.runtime.downloads.isDownloading(remote), false);
  m.setProgress([
    new DownloadState(20 * GB, 5 * GB, new DownloadPhaseDownloading()),
    new DownloadState(20 * GB, 20 * GB, new DownloadPhaseDownloaded()),
  ]);
  const registrations = f.registrations;
  const answer = await f.provider
    .streamSimple(pending, hello(), { sessionId: "session" })
    .result();
  assert.equal(answer.stopReason, "stop", answer.errorMessage);
  assert.deepEqual(f.notifications, [
    `Downloading ${remote.name} (20.0 GB). Esc stops it. /uzu model download fetches a model ahead of its first use.`,
  ]);
  assert.ok(
    f.statuses.includes(
      `<dim>Downloading ${remote.name}: 25% (5.0 GB of 20.0 GB)</dim>`,
    ),
  );
  await idle();
  // Pi is shown the model as it is now: ready, and with the context limit read from its files.
  assert.ok(f.registrations > registrations);
  assert.equal(f.model(remote.identifier).name, remote.name);
  assert.equal(f.model(remote.identifier).contextWindow, 65536);
  assert.equal(m.runtime.cache.resident, remote.identifier);
});

test("the first use of the engine shows Pi its models when Pi has only the saved list", async (t) => {
  const saved = machine();
  const earlier = await instance(t, saved);
  await earlier.refresh(true);
  const m = machine();
  m.states.set(
    remote.identifier,
    new DownloadState(20 * GB, 20 * GB, new DownloadPhaseDownloaded()),
  );
  const f = await instance(t, m);
  f.setStored(earlier.stored!);
  await f.refresh(false);
  const stale = f.model(remote.identifier);
  assert.match(stale.name, /not downloaded/);
  // Print mode never asks for a fresh list; the request that wakes the engine brings it.
  await f.start(stale);
  assert.equal(m.counts.engines, 1);
  assert.equal(f.registrations, 2);
  assert.equal(f.model(remote.identifier).name, remote.name);
  assert.equal(m.runtime.cache.resident, remote.identifier);
});

test("/uzu model lists, describes, downloads, pauses, resumes and deletes", async (t) => {
  const m = machine();
  const f = await instance(t, m);
  await f.refresh(true);
  await f.start(f.model(local.identifier));
  f.notifications.length = 0;
  assert.deepEqual(f.complete("model info "), [
    `model info ${local.identifier}`,
    `model info ${remote.identifier}`,
  ]);

  await f.run("model list");
  assert.deepEqual(f.notifications.pop()!.split("\n"), [
    "local         your directory, loaded",
    "mirai/remote  not downloaded          20.0 GB",
  ]);
  // Without a name, a model is described if the session uses it, and picked otherwise.
  await f.run("model info");
  assert.deepEqual(f.notifications.pop()!.split("\n"), [
    local.name,
    "identifier  local",
    "status      your directory, loaded",
    "location    /models/local",
    "context     65,536 tokens",
    "input       text",
    "thinking    off",
    "tool calls  several per reply",
    "registry    Test",
  ]);
  await f.run(`model info ${remote.identifier}`);
  const described = f.notifications.pop()!;
  assert.match(described, /status +not downloaded/);
  assert.match(described, /size +20\.0 GB/);
  assert.match(described, /context +known once downloaded/);

  // A download asked for by name runs in the background and reports when it is done.
  let arrive!: (state: DownloadState | null) => void;
  m.setProgress([
    new DownloadState(20 * GB, 5 * GB, new DownloadPhaseDownloading()),
    new Promise((resolve) => {
      arrive = resolve;
    }),
  ]);
  f.answers.select = remote.identifier;
  await f.run("model download");
  assert.deepEqual(f.asked, ["Model to download"]);
  assert.equal(
    f.notifications.pop(),
    `Downloading ${remote.name} (20.0 GB) in the background. /uzu model pause stops it.`,
  );
  await idle();
  assert.equal(
    f.status,
    `<dim>Downloading ${remote.name}: 25% (5.0 GB of 20.0 GB)</dim>`,
  );
  assert.match(
    f.model(remote.identifier).name,
    /\(not downloaded\)|\(downloading\)/,
  );

  await f.run(`model pause ${remote.identifier}`);
  arrive(null);
  await idle();
  assert.equal(
    f.notifications.pop(),
    `Paused ${remote.name} at 25% (5.0 GB of 20.0 GB). /uzu model resume continues it.`,
  );
  assert.equal(f.status, undefined);
  assert.equal(f.model(remote.identifier).name, `${remote.name} (paused)`);

  m.setProgress([
    new DownloadState(20 * GB, 20 * GB, new DownloadPhaseDownloaded()),
  ]);
  await f.run(`model resume ${remote.identifier}`);
  await idle();
  assert.deepEqual(f.notifications.splice(0), [
    `Resuming ${remote.name} (20.0 GB) in the background. /uzu model pause stops it.`,
    `Downloaded ${remote.name}`,
  ]);
  assert.equal(f.model(remote.identifier).name, remote.name);

  // Forms that do not apply say why, and a model the session has loaded is let go before it is deleted.
  for (const [form, reason] of [
    [`model download ${remote.identifier}`, "is already downloaded"],
    [`model pause ${remote.identifier}`, "is not downloading"],
    [`model resume ${remote.identifier}`, "has no download to resume"],
    [
      `model delete ${local.identifier}`,
      "is a directory of yours, which Uzu does not delete",
    ],
    ["model info nonsense", "Uzu has no model nonsense"],
  ] as const) {
    await f.run(form);
    assert.ok(f.notifications.pop()!.endsWith(reason), form);
  }
  await f.select(f.model(remote.identifier), f.model(local.identifier));
  assert.equal(m.runtime.cache.resident, remote.identifier);
  f.answers.confirm = false;
  await f.run(`model delete ${remote.identifier}`);
  assert.equal(m.counts.deletes, 0);
  f.answers.confirm = true;
  await f.run(`model delete ${remote.identifier}`);
  await idle();
  assert.equal(m.counts.deletes, 1);
  assert.equal(m.runtime.cache.resident, undefined);
  assert.equal(f.notifications.pop(), `Deleted ${remote.name}`);
  assert.equal(
    f.model(remote.identifier).name,
    `${remote.name} (not downloaded)`,
  );

  // A run without a user cannot be asked or told anything: the command is the download, and fails aloud.
  const headless = f.context(undefined, [], false);
  m.setProgress([
    new DownloadState(20 * GB, 20 * GB, new DownloadPhaseDownloaded()),
  ]);
  await f.run(`model download ${remote.identifier}`, headless);
  assert.equal(m.states.get(remote.identifier)!.isDownloaded, true);
  await assert.rejects(f.run("model pause", headless), /no model to pause/);
  await assert.rejects(
    f.run(`model download ${remote.identifier}`, headless),
    /is already downloaded/,
  );
});

test("deleting a model that is still loading waits for the load and then lets the model go", async (t) => {
  const m = machine();
  m.states.set(
    remote.identifier,
    new DownloadState(20 * GB, 20 * GB, new DownloadPhaseDownloaded()),
  );
  const f = await instance(t, m);
  await f.refresh(true);
  const finishLoad = m.holdLoad();
  await f.start(f.model(remote.identifier));
  assert.equal(m.counts.loads, 1);
  assert.equal(m.runtime.cache.resident, undefined);
  await f.run(`model delete ${remote.identifier}`);
  await idle();
  // The files are not touched while the engine reads them.
  assert.equal(m.counts.deletes, 0);
  assert.equal(
    f.status,
    `<dim>Loading ${remote.name} • Deleting ${remote.name}</dim>`,
  );
  await f.run(`model delete ${remote.identifier}`);
  assert.match(f.notifications.at(-1)!, /is already being deleted$/);
  // Selecting the model again meanwhile does not load what is about to go.
  await f.select(other, f.model(remote.identifier));
  await f.select(f.model(remote.identifier), other);
  finishLoad();
  await idle();
  assert.deepEqual(m.residentAtDelete, [undefined]);
  assert.equal(m.runtime.cache.resident, undefined);
  assert.equal(f.notifications.at(-1), `Deleted ${remote.name}`);
  assert.equal(m.counts.loads, 1);
});

test("/uzu stats and the footer follow the session's model, its branch, and what was chosen before", async (t) => {
  const m = machine();
  const f = await instance(t, m);
  await f.refresh(true);
  const definition = f.model(local.identifier);
  await f.start(definition);
  // /uzu is only where the forms live, so it is described by naming them.
  assert.equal(f.description, "Uzu commands: stats, model, footer");
  await f.run("stats");
  assert.deepEqual(f.notifications, ["No Uzu requests yet."]);
  await f.provider
    .streamSimple(definition, hello(), { sessionId: "session" })
    .result();
  const status = "<dim>42.5 t/s • 100.0 t/s prefill • ttft 0.10s</dim>";
  assert.equal(f.status, status);
  assert.equal(f.entries.length, 1);
  assert.equal(f.entries[0]?.customType, STATS_ENTRY_TYPE);
  await f.provider
    .streamSimple(definition, hello(), { sessionId: "session" })
    .result();
  assert.equal(f.entries.length, 2);
  // The latest requests are listed above a summary of all of them; a count says how many.
  await f.run("stats");
  const [older, newer, summary, ...rest] = f.notifications.at(-1)!.split("\n");
  assert.deepEqual(rest, []);
  assert.match(older!, /^\d\d:\d\d:\d\d {2}local {2}42\.5 t\/s/);
  assert.match(summary!, /^2 requests • decode 42\.5 t\/s median/);
  await f.run("stats 1");
  assert.deepEqual(f.notifications.at(-1)!.split("\n"), [newer, summary]);

  // /tree switching branches updates both the footer and /uzu stats.
  const emptyBranch = f.context(definition, []);
  await f.emit({ type: "session_tree" }, emptyBranch);
  assert.equal(f.status, undefined);
  await f.run("stats", emptyBranch);
  assert.equal(f.notifications.at(-1), "No Uzu requests yet.");
  await f.emit({ type: "session_tree" });
  assert.equal(f.status, status);
  // Switching away from Uzu hides the footer; switching back restores it.
  await f.select(other, definition);
  assert.equal(f.status, undefined);
  await f.select(definition, other);
  assert.equal(f.status, status);

  // The footer toggle is remembered by every later session.
  await f.run("footer");
  assert.equal(f.status, undefined);
  assert.equal(f.notifications.at(-1), "Uzu footer speed line hidden");
  assert.deepEqual(JSON.parse(await readFile(f.settingsFile, "utf8")), {
    footer: false,
  });
  await f.shutdown("new");
  const next = await instance(t, m, "next", f.settingsFile);
  await next.start(definition, "new");
  // The new session reads the recorded speeds of its own branch; here the same ones.
  await next.emit(
    { type: "session_tree" },
    next.context(definition, f.entries),
  );
  assert.equal(next.status, undefined);
  await next.run("footer on");
  assert.equal(next.status, status);
  assert.equal(next.notifications.at(-1), "Uzu footer speed line shown");
  await next.run("footer off");
  assert.equal(next.status, undefined);

  await next.run("stats many");
  assert.equal(
    next.notifications.at(-1),
    '"many" is not a number of requests to show',
  );
  // Unknown forms and trailing arguments show help.
  for (const invalid of ["", "nonsense", "footer on extra", "model"]) {
    await next.run(invalid);
    assert.match(
      next.notifications.at(-1)!,
      /^ {2}\/uzu stats \[count\] +show/,
      invalid,
    );
    assert.match(next.notifications.at(-1)!, /\/uzu model delete \[model\]/);
  }
});
