/**
 * Everything `/uzu` answers to, as a tree. Help, completions and dispatch all read it, so a form
 * that works is a form that gets offered.
 */
export interface Command<Context> {
  readonly name: string;
  readonly description: string;
  readonly children?: readonly Command<Context>[];
  /** What may follow the form's name, such as a model, and the values to offer for it. */
  readonly argument?: {
    readonly name: string;
    readonly values: () => readonly Offer[];
  };
  /** Absent for a name that only groups the forms below it. */
  readonly run?: (context: Context, argument?: string) => unknown;
}

/** Something that may be typed next, with what the menu says about it. */
export interface Offer {
  readonly name: string;
  readonly description: string;
}

type Commands<Context> = readonly Command<Context>[];

/** Every form as it is typed, nested forms following the one they extend. */
function forms<Context>(commands: Commands<Context>, path: string) {
  return commands.flatMap((command): [string, string][] => {
    const full = `${path} ${command.name}`;
    const typed = command.argument
      ? `${full} [${command.argument.name}]`
      : full;
    return [
      ...(command.run
        ? [[typed, command.description] as [string, string]]
        : []),
      ...forms(command.children ?? [], full),
    ];
  });
}

export function formatHelp<Context>(
  commands: Commands<Context>,
  root: string,
): string {
  const rows = forms(commands, root);
  const width = Math.max(...rows.map(([form]) => form.length)) + 2;
  return rows
    .map(([form, description]) => `  ${form.padEnd(width)}${description}`)
    .join("\n");
}

/** What the text asks to run and the argument it gives it, if the text is one of the forms. */
export function resolveCommand<Context>(
  commands: Commands<Context>,
  text: string,
):
  | { run: NonNullable<Command<Context>["run"]>; argument?: string }
  | undefined {
  let rest = text.trim();
  let level = commands;
  let command: Command<Context> | undefined;
  while (rest) {
    const [word = ""] = rest.split(/\s+/, 1);
    const next = level.find((candidate) => candidate.name === word);
    if (!next) break;
    command = next;
    level = next.children ?? [];
    rest = rest.slice(word.length).trimStart();
  }
  if (!command?.run || (rest && !command.argument)) return undefined;
  return { run: command.run, argument: rest || undefined };
}

/** What may be typed after a form: the forms below it, and values for its argument. */
function following<Context>(command: Command<Context>, path: string[]) {
  return [
    ...(command.children ?? []).map(({ name, description, ...child }) => ({
      // A form that takes more is completed up to where the more begins.
      value: `${[...path, name].join(" ")}${child.children || child.argument ? " " : ""}`,
      label: name,
      description,
    })),
    ...(command.argument?.values() ?? []).map(({ name, description }) => ({
      value: [...path, name].join(" "),
      label: name,
      description,
    })),
  ];
}

/**
 * The menu for what is typed after the command's name, up to the cursor. Pi replaces all of it
 * with the chosen value, so a value carries the whole text rather than the word being finished.
 *
 * While the menu is open, Pi's editor gives Enter to the highlighted entry instead of running the
 * command. So the menu closes as soon as what is typed runs as it stands: Enter must run it. The
 * price is paid after such a form that can also be continued, like `footer`: the editor opens a
 * closed menu on a letter but not on a space, so what can follow shows with its first letter.
 * A name that only groups forms has nothing to run, and offers them once it is typed in full.
 */
export function completeArgument<Context>(
  commands: Commands<Context>,
  text: string,
) {
  const typed = text.trimStart();
  const path = typed.split(/\s+/).filter(Boolean);
  const partial = !typed || /\s$/.test(text) ? "" : (path.pop() ?? "");
  let command: Command<Context> = {
    name: "",
    description: "",
    children: commands,
  };
  for (const word of path) {
    const next = command.children?.find(({ name }) => name === word);
    if (!next) return [];
    command = next;
  }
  const matches = following(command, path).filter(({ label }) =>
    label.startsWith(partial),
  );
  if (matches.length !== 1 || matches[0]!.label !== partial) return matches;
  const group = command.children?.find(
    ({ name, run }) => name === partial && !run,
  );
  return group ? following(group, [...path, partial]) : [];
}
