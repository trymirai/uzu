import assert from "node:assert/strict";
import { test } from "node:test";
import { COMMANDS, completeArgument, formatHelp } from "../src/commands.js";

test("help lists every form the command answers to", () => {
  assert.deepEqual(formatHelp().split("\n"), [
    "  /uzu stats       show the speeds of the recorded requests",
    "  /uzu footer      show or hide the speed line in the footer",
    "  /uzu footer on   show the speed line in the footer",
    "  /uzu footer off  hide the speed line in the footer",
  ]);
});

test("completions finish the word being typed and carry the whole argument", () => {
  // Pi replaces everything after "/uzu " with the value, so a nested form repeats its parent.
  assert.deepEqual(
    completeArgument("").map((item) => item.value),
    ["stats", "footer"],
  );
  assert.deepEqual(
    completeArgument("foot").map((item) => item.value),
    ["footer"],
  );
  assert.deepEqual(
    completeArgument("footer ").map((item) => item.value),
    ["footer on", "footer off"],
  );
  assert.deepEqual(
    completeArgument("footer o").map((item) => item.value),
    ["footer on", "footer off"],
  );
  assert.deepEqual(
    completeArgument("stats").map((item) => item.value),
    [],
  );
  assert.deepEqual(
    completeArgument("footer").map((item) => item.value),
    [],
  );
  assert.deepEqual(
    completeArgument("footer on").map((item) => item.value),
    [],
  );
  assert.deepEqual(
    completeArgument("footer off").map((item) => item.value),
    [],
  );
  assert.deepEqual(
    completeArgument("footer off ").map((item) => item.value),
    [],
  );
  assert.deepEqual(
    completeArgument("stats ").map((item) => item.value),
    [],
  );
  assert.deepEqual(completeArgument("nope")[0], undefined);
  assert.equal(
    completeArgument("foot")[0]?.description,
    COMMANDS[1]?.description,
  );
});
