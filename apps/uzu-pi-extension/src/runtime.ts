import { Engine, EngineConfig, type Model } from "@trymirai/uzu";
import { SessionCache } from "./cache.js";
import { Downloads } from "./download.js";
import { discoverModels, type Catalog } from "./models.js";

export type RuntimeEngine = Pick<
  Engine,
  | "model"
  | "modelsOnDevice"
  | "downloadStates"
  | "chatModelInfo"
  | "download"
  | "downloader"
  | "stopDownloads"
  | "chatInstance"
  | "chatWithInstance"
>;

async function createEngine(): Promise<Engine> {
  // Only what on-device models need is read from the environment. The engine can also reach
  // cloud and local servers, but those are Pi's to connect, with the credentials Pi manages.
  const environment = EngineConfig.from_env();
  const config = EngineConfig.create();
  config.miraiApiKey = environment.miraiApiKey;
  config.huggingfaceApiKey = environment.huggingfaceApiKey;
  config.localPath = environment.localPath;
  return Engine.create(config);
}

/**
 * What every Uzu extension instance of a process shares. Pi builds a new instance for each session
 * it starts, including on /new, /resume and /fork, so anything that should outlive a session lives
 * here: the engine, the loaded model, running downloads, and the model list.
 */
export class Runtime {
  private starting?: Promise<RuntimeEngine>;
  private readonly sessions = new Set<object>();
  private handedOver = false;
  private discoveries = 0;
  /** What the engine listed last; absent until it has listed its models in this process. */
  catalog?: Catalog;
  /** Catalog errors already shown, so that each is shown once. */
  readonly reported = new Set<string>();
  readonly cache = new SessionCache(() => this.engine());
  readonly downloads = new Downloads(() => this.engine());

  constructor(
    private readonly create: () => Promise<RuntimeEngine> = createEngine,
    private readonly retire: () => void = () => {},
  ) {}

  /** The engine, created when first needed: creating it does nothing a Pi that never uses Uzu needs. */
  engine(): Promise<RuntimeEngine> {
    if (!this.starting) {
      const starting = this.create();
      this.starting = starting;
      // A failed start is tried again by whoever needs the engine next.
      starting.catch(() => {
        if (this.starting === starting) this.starting = undefined;
      });
    }
    return this.starting;
  }

  /**
   * Asks the engine for its models. The first time this reaches the registry, which is why the
   * model list Pi saved stands in until then. Of overlapping calls, the latest decides the catalog.
   */
  async discover(signal?: AbortSignal): Promise<Catalog> {
    const turn = ++this.discoveries;
    const catalog = await discoverModels(await this.engine(), signal);
    if (turn === this.discoveries || !this.catalog) this.catalog = catalog;
    return this.catalog ?? catalog;
  }

  /** Adds a session, and says whether it takes the place of one that left its model loaded for it. */
  /**
   * Removes a model's files from this device. The engine waits for every user of them, this
   * process included, so the loaded model is let go first, even one that is still loading.
   */
  delete(model: Model): Promise<void> {
    return this.downloads.delete(model, () =>
      this.cache.release(model.identifier),
    );
  }

  attach(session: object): boolean {
    this.sessions.add(session);
    const inherits = this.handedOver;
    this.handedOver = false;
    return inherits;
  }

  /**
   * Ends a session's use of the runtime. One that Pi is replacing leaves everything in place for
   * its successor. When the last one ends otherwise, the model is let go and downloads are stopped
   * so that they keep what they fetched: the process is exiting, or reloading its extensions.
   */
  async detach(session: object, replaced: boolean): Promise<void> {
    if (!this.sessions.delete(session)) return;
    this.handedOver = replaced;
    if (replaced || this.sessions.size) return;
    this.retire();
    await this.cache.release();
    // The engine stops what is running. A download still being started would begin after that
    // and go on with nobody to stop it or to keep what it fetched.
    await this.downloads.whenStarted();
    if (this.starting)
      await this.starting.then(
        (engine) => engine.stopDownloads(),
        () => {},
      );
  }
}

const shared = Symbol.for("@trymirai/uzu-pi-extension/runtime");

/**
 * The runtime of this process. It is kept on `globalThis` because Pi may evaluate the extension's
 * module again, for a session in another directory for instance, and the copies must not each
 * load the model.
 */
export function sharedRuntime(): Runtime {
  const holder = globalThis as { [shared]?: Runtime };
  return (holder[shared] ??= new Runtime(createEngine, () => {
    delete holder[shared];
  }));
}
