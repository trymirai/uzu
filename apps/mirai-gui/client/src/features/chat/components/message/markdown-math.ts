import type { Code, Construct, Extension, State, Token, TokenizeContext, Tokenizer } from "micromark-util-types";

declare module "micromark-util-types" {
  // Module augmentation only merges into an interface.
  // eslint-disable-next-line @typescript-eslint/consistent-type-definitions
  interface TokenTypeMap {
    mathText: "mathText";
    mathTextData: "mathTextData";
    mathTextSequence: "mathTextSequence";
    mathDisplaySequence: "mathDisplaySequence";
  }
}

const DOLLAR = 36;
const BACKSLASH = 92;
const BACKTICK = 96;
const LEFT_PAREN = 40;
const RIGHT_PAREN = 41;
const LEFT_BRACKET = 91;
const RIGHT_BRACKET = 93;
const LEFT_BRACE = 123;
const RIGHT_BRACE = 125;

// micromark passes line endings, tabs and virtual spaces as negative codes.
const isLineEnding = (code: Code): boolean => code !== null && code < -2;
const isSpace = (code: Code): boolean => code !== null && (code < 0 || code === 32);
const isDigit = (code: Code): boolean => code !== null && code >= 48 && code <= 57;
const isAsciiLetter = (code: Code): boolean =>
  code !== null && ((code >= 65 && code <= 90) || (code >= 97 && code <= 122));
const isAsciiAlphanumeric = (code: Code): boolean => isDigit(code) || isAsciiLetter(code);

// `$ x $` is math with a math sign inside or as one variable.
const PADDED_MATH = /^ (?![\d ])(?:.*[\\=^_{].*|[A-Za-z]|[A-Z]{2}) $/;

function previousDollar(this: TokenizeContext, code: Code): boolean {
  if (code === DOLLAR) return this.events[this.events.length - 1]?.[1].type === "characterEscape";
  return !isAsciiAlphanumeric(code);
}

// Pandoc's rules keep prices and shell text as text: `$5 to $10`, `$HOME/bin:$PATH`.
const tokenizeDollarMath: Tokenizer = function (effects, ok, nok) {
  let depth = 0;
  let size = 0;
  let last: Code = null;
  // The text of a `$ x $` span, checked when it closes.
  let padded: string | null = null;

  const start: State = (code) => {
    // micromark asks `previous` only when no other construct claims the `$`.
    if (!previousDollar.call(this, this.previous)) return nok(code);
    effects.enter("mathText");
    effects.enter("mathTextSequence");
    effects.consume(code);
    effects.exit("mathTextSequence");
    return open;
  };

  const open: State = (code) => {
    if (code === null || code === DOLLAR || isLineEnding(code)) return nok(code);
    effects.enter("mathTextData");
    if (!isSpace(code)) return data(code);
    padded = "";
    return data(code);
  };

  const data: State = (code) => {
    if (code === null || isLineEnding(code) || code === BACKTICK) return nok(code);
    if (code === DOLLAR) {
      if (depth !== 0) return nok(code);
      if (padded === null ? isSpace(last) : !PADDED_MATH.test(padded)) return nok(code);
      effects.exit("mathTextData");
      effects.enter("mathTextSequence");
      effects.consume(code);
      effects.exit("mathTextSequence");
      effects.exit("mathText");
      return after;
    }
    if (code === LEFT_BRACE) depth += 1;
    if (code === RIGHT_BRACE) {
      if (depth === 0) return nok(code);
      depth -= 1;
    }
    effects.consume(code);
    last = code;
    size += 1;
    if (padded !== null) padded += isSpace(code) ? " " : String.fromCharCode(code);
    return code === BACKSLASH ? escaped : data;
  };

  // `\$` and `\{` belong to the formula.
  const escaped: State = (code) => {
    if (code === null || isLineEnding(code)) return nok(code);
    effects.consume(code);
    last = code;
    size += 1;
    if (padded !== null) padded += String.fromCharCode(code);
    return data;
  };

  const after: State = (code) => {
    if (isDigit(code) || code === DOLLAR) return nok(code);
    const shell = isAsciiLetter(code) || code === LEFT_PAREN || code === LEFT_BRACE;
    return shell && size > 1 ? nok(code) : ok(code);
  };

  return start;
};

// Runs before markdown's `\(` escape and falls back to it.
const tokenizeDelimitedMath: Tokenizer = function (effects, ok, nok) {
  let display = false;
  let filled = false;
  let token: Token;

  const start: State = (code) => {
    effects.enter("mathText");
    token = effects.enter("mathTextSequence");
    effects.consume(code);
    return opener;
  };

  const opener: State = (code) => {
    if (code !== LEFT_PAREN && code !== LEFT_BRACKET) return nok(code);
    display = code === LEFT_BRACKET;
    if (display) token.type = "mathDisplaySequence";
    effects.consume(code);
    effects.exit(token.type);
    return between;
  };

  const between: State = (code) => {
    if (code === null) return nok(code);
    if (isLineEnding(code)) {
      if (!display) return nok(code);
      effects.enter("lineEnding");
      effects.consume(code);
      effects.exit("lineEnding");
      return between;
    }
    token = effects.enter("mathTextData");
    if (code === BACKSLASH) {
      effects.consume(code);
      return afterBackslash;
    }
    return data(code);
  };

  const data: State = (code) => {
    if (code === null || isLineEnding(code) || code === BACKSLASH) {
      effects.exit("mathTextData");
      return between(code);
    }
    if (!isSpace(code)) filled = true;
    effects.consume(code);
    return data;
  };

  const afterBackslash: State = (code) => {
    if (code === (display ? RIGHT_BRACKET : RIGHT_PAREN)) {
      if (!filled) return nok(code);
      token.type = display ? "mathDisplaySequence" : "mathTextSequence";
      effects.consume(code);
      effects.exit(token.type);
      effects.exit("mathText");
      return ok;
    }
    if (code === null || isLineEnding(code)) {
      effects.exit("mathTextData");
      return between(code);
    }
    filled = true;
    effects.consume(code);
    effects.exit("mathTextData");
    return between;
  };

  return start;
};

const dollarMath: Construct = { name: "chatDollarMath", tokenize: tokenizeDollarMath, previous: previousDollar };
const delimitedMath: Construct = { name: "chatDelimitedMath", tokenize: tokenizeDelimitedMath };

const syntax: Extension = { text: { [DOLLAR]: dollarMath, [BACKSLASH]: delimitedMath } };

type HastCode = { type: "element"; tagName: "code"; properties: { className: string[] }; children: unknown[] };
type MathNode = {
  type: string;
  value?: string;
  children?: MathNode[];
  data?: { hName?: string; hProperties?: { className?: string[] }; hChildren?: unknown[] };
};

const DISPLAY_CLASSES = ["language-math", "math-display"];

const displayMath = {
  enter: {
    mathDisplaySequence(this: { stack: MathNode[] }) {
      const node = this.stack[this.stack.length - 2];
      if (node?.type === "inlineMath" && node.data?.hProperties) node.data.hProperties.className = DISPLAY_CLASSES;
    },
  },
};

// Streamdown's sanitizer drops `math-display`, so display math goes out as `pre > code`.
const toDisplayBlocks = (node: MathNode): void => {
  if (node.type === "inlineMath" && node.data?.hProperties?.className === DISPLAY_CLASSES) {
    const code: HastCode = {
      type: "element",
      tagName: "code",
      properties: { className: DISPLAY_CLASSES },
      children: [{ type: "text", value: node.value ?? "" }],
    };
    node.data = { hName: "pre", hChildren: [code] };
  }
  node.children?.forEach(toDisplayBlocks);
};

type RemarkData = { micromarkExtensions?: Extension[]; fromMarkdownExtensions?: unknown[] };

/** Adds `$...$`, `\(...\)` and `\[...\]` to the math that remark-math already parses. */
export function remarkChatMath(this: { data(): object }): (tree: MathNode) => void {
  const data: RemarkData = this.data();
  (data.micromarkExtensions ??= []).push(syntax);
  (data.fromMarkdownExtensions ??= []).push(displayMath);
  return toDisplayBlocks;
}
