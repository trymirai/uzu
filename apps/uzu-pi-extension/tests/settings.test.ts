import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { readSettings, writeSettings } from "../src/settings.js";

test("settings default until written, keep what they do not know, and refuse a file they cannot read", async (t) => {
  const directory = await mkdtemp(join(tmpdir(), "uzu-settings-"));
  t.after(() => rm(directory, { recursive: true }));
  // The agent directory may not exist yet when the first setting is saved.
  const path = join(directory, "agent", "uzu.json");
  assert.deepEqual(await readSettings(path), { footer: true });
  await writeSettings(path, { footer: false });
  assert.deepEqual(await readSettings(path), { footer: false });

  await writeFile(path, JSON.stringify({ footer: "yes", later: [1] }));
  assert.deepEqual(await readSettings(path), { footer: true });
  await writeSettings(path, { footer: false });
  assert.deepEqual(JSON.parse(await readFile(path, "utf8")), {
    footer: false,
    later: [1],
  });

  for (const broken of ["{", "[]"]) {
    await writeFile(path, broken);
    await assert.rejects(readSettings(path));
    await assert.rejects(writeSettings(path, { footer: true }));
    assert.equal(await readFile(path, "utf8"), broken);
  }
});
