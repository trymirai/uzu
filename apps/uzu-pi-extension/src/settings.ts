import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname } from "node:path";

/**
 * What `/uzu` remembers from one session to the next. Pi gives extensions no settings of their own
 * to write, so these are a file beside Pi's, as Pi's MCP extension keeps `mcp.json` there.
 */
export interface Settings {
  /** Whether the footer shows the speed of the latest request. */
  footer: boolean;
}

async function load(path: string): Promise<Record<string, unknown>> {
  let text: string;
  try {
    text = await readFile(path, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return {};
    throw error;
  }
  const value: unknown = JSON.parse(text);
  if (!value || typeof value !== "object" || Array.isArray(value))
    throw new Error("expected a JSON object");
  return value as Record<string, unknown>;
}

export async function readSettings(path: string): Promise<Settings> {
  const stored = await load(path);
  return { footer: typeof stored.footer === "boolean" ? stored.footer : true };
}

export async function writeSettings(
  path: string,
  change: Partial<Settings>,
): Promise<void> {
  // Whatever else the file holds is kept: it may be a newer version's, or the user's.
  const next = { ...(await load(path)), ...change };
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.${process.pid}.tmp`;
  await writeFile(temporary, `${JSON.stringify(next, null, 2)}\n`);
  await rename(temporary, path);
}
