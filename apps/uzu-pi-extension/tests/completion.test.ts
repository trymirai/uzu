/**
 * How typing `/uzu …` should feel, tried in Pi's own editor: the keys go to the editor Pi puts on
 * the screen, the menu is read off what it renders, and what Enter submits is given to the command.
 *
 * The tests marked `todo` say what would be right and is out of the extension's hands. They fail
 * today because of how Pi's editor treats any command's arguments.
 */
import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { stripVTControlCharacters } from "node:util";
import {
  CombinedAutocompleteProvider,
  Editor,
  type TUI,
} from "@earendil-works/pi-tui";
import {
  DownloadPhaseDownloaded,
  DownloadPhaseDownloading,
  DownloadState,
} from "@trymirai/uzu";
import {
  GB,
  idle,
  instance,
  local,
  machine,
  other,
  remote,
} from "./support.js";

const keys = {
  enter: "\r",
  tab: "\t",
  backspace: "\x7f",
  down: "\x1b[B",
  escape: "\x1b",
};

/** A Pi session with the extension in it, and the editor its user types into. */
async function session(t: TestContext, { listed = true, m = machine() } = {}) {
  const f = await instance(t, m);
  if (listed) await f.refresh(true);
  await f.start(other);
  f.notifications.length = 0;
  const plain = (text: string) => text;
  const editor = new Editor(
    {
      requestRender() {},
      terminal: { rows: 40, columns: 100 },
    } as unknown as TUI,
    {
      borderColor: plain,
      selectList: {
        selectedPrefix: plain,
        selectedText: plain,
        description: plain,
        scrollInfo: plain,
        noMatch: plain,
      },
    },
    { autocompleteMaxVisible: 20 },
  );
  // Pi's interactive mode hands its editor the commands like this, built-in ones among them.
  editor.setAutocompleteProvider(
    new CombinedAutocompleteProvider(
      [
        { name: "model", description: "Select model" },
        { name: "undo", description: "Undo the last change" },
        {
          name: "uzu",
          description: f.description,
          getArgumentCompletions: f.completions,
        },
      ],
      process.cwd(),
    ),
  );
  const submitted: string[] = [];
  editor.onSubmit = (text) => submitted.push(text);
  const settle = async () => {
    await Promise.resolve();
    await new Promise((resolve) => setImmediate(resolve));
  };
  /** The menu as rendered: its rows as [label, description], and which row is highlighted. */
  const rows = () => {
    const lines = editor.render(100).map(stripVTControlCharacters);
    const below = lines.slice(
      lines.findLastIndex((line) => /^─+$/.test(line)) + 1,
    );
    return below.map((line) => {
      const [label = "", description = ""] = line
        .slice(2)
        .trim()
        .split(/ {2,}/);
      return { selected: line.startsWith("→"), label, description };
    });
  };
  return {
    f,
    m,
    submitted,
    async type(text: string) {
      for (const character of text) {
        editor.handleInput(character);
        await settle();
      }
    },
    async press(...names: (keyof typeof keys)[]) {
      for (const name of names) {
        editor.handleInput(keys[name]);
        await settle();
      }
    },
    get text() {
      return editor.getText();
    },
    /** The labels of the menu, the highlighted one in brackets; undefined while it is closed. */
    get menu() {
      return editor.isShowingAutocomplete()
        ? rows().map(({ selected, label }) => (selected ? `[${label}]` : label))
        : undefined;
    },
    get descriptions() {
      return Object.fromEntries(
        rows().map(({ label, description }) => [label, description]),
      );
    },
    /** Gives what Enter submitted to the command, as Pi does, and returns what the command said. */
    async run() {
      const line = submitted.at(-1) ?? "";
      assert.ok(line.startsWith("/uzu"), `nothing submitted to /uzu: ${line}`);
      await f.run(line.slice("/uzu".length));
      await idle();
      return f.notifications.at(-1);
    },
  };
}

const forms = ["list", "info", "download", "pause", "resume", "delete"];

test("the menu leads from the command into its forms as they are typed", async (t) => {
  const s = await session(t);
  await s.type("/uzu");
  assert.deepEqual(s.menu, ["[uzu]"]);
  assert.equal(s.descriptions.uzu, "Uzu commands: stats, model, footer");
  await s.type(" ");
  assert.deepEqual(s.menu, ["[stats]", "model", "footer"]);
  await s.type("m");
  assert.deepEqual(s.menu, ["[model]"]);
  // A name that only groups forms shows them as soon as it is typed out, and across the space.
  await s.type("odel");
  assert.deepEqual(s.menu, ["[list]", ...forms.slice(1)]);
  await s.type(" ");
  assert.deepEqual(s.menu, ["[list]", ...forms.slice(1)]);
  await s.type("l");
  assert.deepEqual(s.menu, ["[list]"]);
  // Nothing can follow `list`, so the menu gets out of the way and Enter runs it.
  await s.type("ist");
  assert.equal(s.menu, undefined);
  await s.press("enter");
  assert.deepEqual(s.submitted, ["/uzu model list"]);
  assert.match((await s.run())!, /^local +your directory/);
});

test("a form that nothing can follow runs on the first Enter", async (t) => {
  for (const [line, said] of [
    ["/uzu footer on", /speed line shown/],
    ["/uzu footer off", /speed line hidden/],
    ["/uzu stats", /No Uzu requests yet/],
    ["/uzu stats 20", /No Uzu requests yet/],
    ["/uzu model list", /^local/],
  ] as const) {
    const s = await session(t);
    await s.type(line);
    assert.equal(s.menu, undefined, line);
    await s.press("enter");
    assert.deepEqual(s.submitted, [line]);
    assert.match((await s.run())!, said, line);
  }
});

test("a form that runs as it stands runs on the first Enter, though more could follow it", async (t) => {
  const s = await session(t);
  await s.type("/uzu foote");
  assert.deepEqual(s.menu, ["[footer]"]);
  await s.type("r");
  assert.equal(s.menu, undefined);
  await s.press("enter");
  assert.deepEqual(s.submitted, ["/uzu footer"]);
  assert.match((await s.run())!, /speed line hidden/);

  // What can follow it shows with its first letter.
  await s.type("/uzu footer o");
  assert.deepEqual(s.menu, ["[on]", "off"]);
  assert.deepEqual(s.descriptions, {
    on: "show the speed line in the footer",
    off: "hide the speed line in the footer",
  });
  await s.type("f");
  assert.deepEqual(s.menu, ["[off]"]);
  await s.press("tab");
  assert.equal(s.text, "/uzu footer off");
  assert.equal(s.menu, undefined);
  await s.press("enter");
  assert.equal(s.submitted.at(-1), "/uzu footer off");

  // The arrow keys choose among them as well.
  await s.type("/uzu footer o");
  await s.press("down", "enter");
  assert.equal(s.text, "/uzu footer off");
  await s.press("enter");
  assert.equal(s.submitted.at(-1), "/uzu footer off");
});

test("taking an entry that more can follow leaves the cursor where the more goes", async (t) => {
  const s = await session(t);
  await s.type("/uzu f");
  assert.deepEqual(s.menu, ["[footer]"]);
  await s.press("tab");
  assert.equal(s.text, "/uzu footer ");
  // The next letter continues it without a space to type first.
  await s.type("o");
  assert.deepEqual(s.menu, ["[on]", "off"]);
  await s.press("enter", "enter");
  assert.deepEqual(s.submitted, ["/uzu footer on"]);

  // Left as it is, it runs as it stands.
  await s.type("/uzu f");
  await s.press("enter", "enter");
  assert.equal(s.submitted.at(-1), "/uzu footer");
  assert.match((await s.run())!, /speed line (shown|hidden)/);

  await s.type("/uzu mo");
  await s.press("tab");
  assert.equal(s.text, "/uzu model ");
  await s.type("i");
  assert.deepEqual(s.menu, ["[info]"]);
  await s.press("tab");
  assert.equal(s.text, "/uzu model info ");
  await s.type("m");
  assert.deepEqual(s.menu, ["[mirai/remote]"]);
  await s.press("tab", "enter");
  assert.deepEqual(s.submitted.at(-1), "/uzu model info mirai/remote");
  assert.match((await s.run())!, /identifier +mirai\/remote/);
});

/** Empties the editor, as the user would to start over. */
async function clear(s: Awaited<ReturnType<typeof session>>) {
  await s.press("escape");
  while (s.text) await s.press("backspace");
  await s.press("escape");
}

/** Every model a form offers: erasing back to the space after it opens the menu on all of them. */
async function offered(s: Awaited<ReturnType<typeof session>>, form: string) {
  await clear(s);
  await s.type(`/uzu model ${form} x`);
  await s.press("backspace");
  const result = { menu: s.menu, descriptions: s.descriptions };
  await clear(s);
  return result;
}

test("a form that takes a model offers the models it applies to, and says where each stands", async (t) => {
  const s = await session(t);
  // Without a model the form runs as it stands: here it asks which one, in a dialog.
  await s.type("/uzu model info");
  assert.equal(s.menu, undefined);
  await s.press("enter");
  s.f.answers.select = local.identifier;
  assert.match((await s.run())!, /identifier +local/);

  await s.type("/uzu model info m");
  assert.deepEqual(s.menu, ["[mirai/remote]"]);
  assert.deepEqual(s.descriptions, { "mirai/remote": "not downloaded" });
  await s.type("irai/remote");
  // Typed out in full, a model is all there is to say.
  assert.equal(s.menu, undefined);
  await s.press("enter");
  assert.equal(s.submitted.at(-1), "/uzu model info mirai/remote");

  assert.deepEqual(await offered(s, "info"), {
    menu: ["[local]", "mirai/remote"],
    descriptions: { local: "your directory", "mirai/remote": "not downloaded" },
  });
  assert.deepEqual((await offered(s, "download")).menu, ["[mirai/remote]"]);
  for (const form of ["pause", "resume", "delete"]) {
    // No model to act on leaves nothing to offer; the form says so itself when it is run.
    assert.equal((await offered(s, form)).menu, undefined, form);
    await s.type(`/uzu model ${form}`);
    await s.press("enter");
    assert.match((await s.run())!, new RegExp(`no model to ${form}`));
  }
});

test("the models a form offers follow what happens to them", async (t) => {
  const m = machine();
  const s = await session(t, { m });
  let arrive!: (state: DownloadState | null) => void;
  m.setProgress([
    new DownloadState(20 * GB, 5 * GB, new DownloadPhaseDownloading()),
    new Promise((resolve) => {
      arrive = resolve;
    }),
  ]);
  await s.f.run(`model download ${remote.identifier}`);
  await idle();
  await s.f.refresh(false);
  assert.deepEqual(await offered(s, "pause"), {
    menu: ["[mirai/remote]"],
    descriptions: { "mirai/remote": "downloading 25% (5.0 GB of 20.0 GB)" },
  });
  await s.type("/uzu model pause m");
  await s.press("enter", "enter");
  assert.deepEqual(s.submitted, ["/uzu model pause mirai/remote"]);
  await s.run();
  arrive(null);
  await idle();
  for (const [form, menu] of [
    ["resume", ["[mirai/remote]"]],
    ["download", ["[mirai/remote]"]],
    ["delete", ["[mirai/remote]"]],
    ["pause", undefined],
  ] as const)
    assert.deepEqual((await offered(s, form)).menu, menu, form);
});

test("before the engine has listed its models, the ones Pi knows are offered", async (t) => {
  const earlier = await session(t);
  const m = machine();
  m.states.set(
    remote.identifier,
    new DownloadState(20 * GB, 20 * GB, new DownloadPhaseDownloaded()),
  );
  const s = await session(t, { listed: false, m });
  s.f.setStored(earlier.f.stored!);
  await s.f.refresh(false);
  assert.equal(m.counts.engines, 0);
  // Typing asks the engine nothing, so every form offers every model until it has been asked.
  assert.deepEqual((await offered(s, "pause")).menu, [
    `[${local.identifier}]`,
    remote.identifier,
  ]);
  assert.equal(m.counts.engines, 0);
});

test("erasing and leaving the menu do what they would anywhere", async (t) => {
  const s = await session(t);
  await s.type("/uzu footer on");
  assert.equal(s.menu, undefined);
  await s.press("backspace");
  assert.deepEqual(s.menu, ["[on]", "off"]);
  // Escape puts the menu away, and Enter then runs what is typed, not what was highlighted.
  await s.press("escape");
  assert.equal(s.menu, undefined);
  await s.press("enter");
  assert.deepEqual(s.submitted, ["/uzu footer o"]);
  assert.match((await s.run())!, /^ {2}\/uzu stats/);
});

test("what is not a form gets no menu", async (t) => {
  for (const line of [
    "/uzu x",
    "/uzu footer on x",
    "/uzu model list x",
    "/uzu modelx",
  ]) {
    const s = await session(t);
    await s.type(line);
    assert.equal(s.menu, undefined, line);
  }
});

const piEditor =
  "Pi's editor decides this for every command, and gives an extension no say";

test(
  "the menu shows what can follow a form that runs as it stands, and Enter still runs it",
  { todo: piEditor },
  async (t) => {
    const s = await session(t);
    await s.type("/uzu footer");
    assert.deepEqual(s.menu?.slice(-2), ["on", "off"]);
    await s.press("enter");
    assert.deepEqual(s.submitted, ["/uzu footer"]);
  },
);

test(
  "a space opens the menu on what can follow",
  { todo: piEditor },
  async (t) => {
    const s = await session(t);
    await s.type("/uzu footer ");
    assert.deepEqual(s.menu, ["[on]", "off"]);
  },
);

test(
  "after an entry is taken, the menu shows what can follow it",
  { todo: piEditor },
  async (t) => {
    const s = await session(t);
    await s.type("/uzu mo");
    await s.press("tab");
    assert.deepEqual(s.menu, ["[list]", ...forms.slice(1)]);
  },
);
