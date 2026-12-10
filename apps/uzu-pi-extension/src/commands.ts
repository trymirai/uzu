/**
 * Everything `/uzu` answers to, as a tree. Help and completions both read it, so a form that works
 * is a form that gets offered.
 */
export interface Command {
  readonly name: string;
  readonly description: string;
  readonly children?: readonly Command[];
}

export const COMMANDS: readonly Command[] = [
  { name: "stats", description: "show the speeds of the recorded requests" },
  {
    name: "footer",
    description: "show or hide the speed line in the footer",
    children: [
      { name: "on", description: "show the speed line in the footer" },
      { name: "off", description: "hide the speed line in the footer" },
    ],
  },
];

/** Every form as it is typed, nested forms following the one they extend. */
function forms(commands: readonly Command[] = COMMANDS, path = "/uzu") {
  return commands.flatMap((command): [string, string][] => {
    const full = `${path} ${command.name}`;
    return [
      [full, command.description],
      ...(command.children ? forms(command.children, full) : []),
    ];
  });
}

export function formatHelp(): string {
  const rows = forms();
  const width = Math.max(...rows.map(([form]) => form.length)) + 2;
  return rows
    .map(([form, description]) => `  ${form.padEnd(width)}${description}`)
    .join("\n");
}

/**
 * Pi hands over everything after `/uzu ` up to the cursor, and a chosen value replaces all of it,
 * so a completion carries the whole argument rather than just the word being finished.
 */
export function completeArgument(argument: string) {
  const typed = argument.trimStart();
  const words = typed.split(/\s+/).filter(Boolean);
  const partial = !typed || argument.endsWith(" ") ? "" : (words.pop() ?? "");
  let level = COMMANDS;
  for (const word of words) {
    const next = level.find((command) => command.name === word)?.children;
    if (!next) return [];
    level = next;
  }
  const matches = level.filter((command) => command.name.startsWith(partial));
  // Once the word is already typed in full, close the popup so Enter submits instead of
  // re-inserting the same text.
  if (matches.length === 1 && matches[0]!.name === partial) return [];
  return matches.map((command) => ({
    value: [...words, command.name].join(" "),
    label: command.name,
    description: command.description,
  }));
}
