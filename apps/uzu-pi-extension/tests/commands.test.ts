import assert from "node:assert/strict";
import { test } from "node:test";
import {
  completeArgument,
  formatHelp,
  resolveCommand,
  type Command,
} from "../src/commands.js";

const ran: string[] = [];
const run = (name: string) => (_context: undefined, argument?: string) =>
  ran.push(argument === undefined ? name : `${name}(${argument})`);
const commands: Command<undefined>[] = [
  {
    name: "stats",
    description: "show speeds",
    argument: { name: "count", values: () => [] },
    run: run("stats"),
  },
  {
    name: "model",
    description: "manage models",
    children: [
      { name: "list", description: "list models", run: run("list") },
      {
        name: "info",
        description: "describe a model",
        argument: {
          name: "model",
          values: () => [
            { name: "mirai/a", description: "downloaded" },
            { name: "mirai/b", description: "not downloaded" },
          ],
        },
        run: run("info"),
      },
    ],
  },
  {
    name: "footer",
    description: "toggle the footer",
    run: run("footer"),
    children: [
      { name: "on", description: "show the footer", run: run("on") },
      { name: "off", description: "hide the footer", run: run("off") },
    ],
  },
];
const complete = (text: string) =>
  completeArgument(commands, text).map((item) => item.value);

test("help lists every form that runs, with the argument it takes", () => {
  assert.deepEqual(formatHelp(commands, "/uzu").split("\n"), [
    "  /uzu stats [count]       show speeds",
    "  /uzu model list          list models",
    "  /uzu model info [model]  describe a model",
    "  /uzu footer              toggle the footer",
    "  /uzu footer on           show the footer",
    "  /uzu footer off          hide the footer",
  ]);
});

test("a form runs with the argument it was given, and nothing else is a form", () => {
  for (const [text, expected] of [
    ["stats", "stats"],
    ["stats 20", "stats(20)"],
    ["  footer  ", "footer"],
    ["footer off", "off"],
    ["model list", "list"],
    ["model info", "info"],
    ["model info mirai/a", "info(mirai/a)"],
    ["model  info   a directory name", "info(a directory name)"],
  ] as const) {
    ran.length = 0;
    const resolved = resolveCommand(commands, text);
    assert.ok(resolved, text);
    resolved.run(undefined, resolved.argument);
    assert.deepEqual(ran, [expected], text);
  }
  for (const text of [
    "",
    "nonsense",
    "footer on extra",
    "model",
    "model list extra",
    "model nonsense",
  ])
    assert.equal(resolveCommand(commands, text), undefined, text);
});

test("completions carry the whole text, up to where more can be typed", () => {
  // Pi replaces everything after "/uzu " with the value, so a nested form repeats its parent. A
  // form that takes more ends in the space the more comes after.
  assert.deepEqual(complete(""), ["stats ", "model ", "footer "]);
  assert.deepEqual(complete("foot"), ["footer "]);
  assert.deepEqual(complete("m"), ["model "]);
  assert.deepEqual(complete("model "), ["model list", "model info "]);
  assert.deepEqual(complete("model i"), ["model info "]);
  assert.deepEqual(complete("footer "), ["footer on", "footer off"]);
  assert.deepEqual(complete("footer o"), ["footer on", "footer off"]);
  assert.deepEqual(complete("model info "), [
    "model info mirai/a",
    "model info mirai/b",
  ]);
  assert.deepEqual(completeArgument(commands, "model info mirai/b"), []);
  assert.deepEqual(completeArgument(commands, "foot"), [
    { value: "footer ", label: "footer", description: "toggle the footer" },
  ]);
  assert.deepEqual(
    completeArgument(commands, "model info mirai/a")[0],
    undefined,
  );
  assert.deepEqual(completeArgument(commands, "model info m")[0], {
    value: "model info mirai/a",
    label: "mirai/a",
    description: "downloaded",
  });
});

test("a name typed in full offers what follows it only if it does not run as it stands", () => {
  // Only a group: there is nothing to run yet.
  assert.deepEqual(complete("model"), ["model list", "model info "]);
  // What runs as it stands closes the menu, so that Enter runs it, whatever could follow.
  for (const finished of [
    "footer",
    "model info",
    "stats",
    "stats ",
    "stats 20",
    "footer on",
    "footer off ",
    "model list",
    "model list ",
    "model info mirai/a ",
    "nope",
    "nope ",
  ])
    assert.deepEqual(complete(finished), [], finished);
});
