#!/usr/bin/env python3
"""Copies compiled Metal kernels into Lean: one file in Kernels/ per kernel below.

    extract.py METAL_DIR           write the files
    extract.py METAL_DIR --check   fail if the committed files differ

METAL_DIR is `out/metal` of a release build of uzu-engine. The script only changes the notation. Anything it does not
know is an error, never skipped. Metadata and attributes carry no behaviour the model has, so they are dropped.
"""
import pathlib
import re
import subprocess
import sys

KERNELS = {
    "ContextRingUpdate": ("sampling/context_ring_update.metallib", "_D17ContextRingUpdate"),
    **{
        f"PrepareInterleavedRows{words}": (
            "matmul/layout/prepare_interleaved_rows.metallib",
            f"_D22PrepareInterleavedRowsS2V{words}",
        )
        for words in (16, 48, 96)
    },
}
BINARY = {"add", "sub", "mul", "udiv", "urem", "and", "or", "xor", "shl", "lshr"}
CALLS = {"air.min.u": "umin", "air.max.u": "umax", "llvm.usub.sat": "usubSat", "llvm.umin": "umin", "llvm.umax": "umax"}
COMPARE = {"eq", "ne", "ult", "ule", "ugt", "uge"}
SIZES = {"i8": 1, "i16": 2, "i32": 4, "i64": 8}
WIDTH = r"i(\d+)"


def operand(text, width=None):
    text = text.strip()
    if match := re.fullmatch(r"%(\d+)", text):
        return f"(.reg {match[1]})"
    if text in ("true", "false"):
        return f"(.lit {int(text == 'true')})"
    value = int(text)
    return f"(.lit {value % 2**width if width else value})"


def instruction(line):
    line = re.sub(r", !.*$", "", line)
    line = re.sub(r" #\d+$", "", line)
    if match := re.fullmatch(r"tail call void @air\.wg\.barrier\(i32 (\d+), i32 \d+, i32 \d+\)", line):
        return f".barrier {match[1]}"
    if match := re.fullmatch(r"store (i\d+) (\S+), i\d+(?: addrspace\(\d\))?\* (\S+), align (\d+)", line):
        size = SIZES[match[1]]
        assert size == int(match[4]), line
        return f".store {size} {operand(match[2], 8 * size)} {operand(match[3])}"
    match = re.fullmatch(r"%(\d+) = (.*)", line)
    assert match, f"unknown instruction: {line}"
    d, rest = match[1], match[2]
    if match := re.fullmatch(rf"(\w+)((?: (?:nuw|nsw|exact))*) {WIDTH} (\S+), (\S+)", rest):
        width = int(match[3])
        values = f"{operand(match[4], width)} {operand(match[5], width)}"
        if match[1] in BINARY and not match[2]:
            return f".bin {d} .{match[1]} {width} {values}"
        if match[1] in ("add", "mul", "shl") and match[2] in (" nuw", " nuw nsw"):
            return f".nowrap {d} .{match[1]} {width - ('nsw' in match[2])} {values}"
    if match := re.fullmatch(rf"tail call {WIDTH} @([\w.]+)\.i\d+\(i\d+ (\S+), i\d+ (\S+)\)", rest):
        width = int(match[1])
        return f".bin {d} .{CALLS[match[2]]} {width} {operand(match[3], width)} {operand(match[4], width)}"
    if match := re.fullmatch(rf"icmp (\w+) {WIDTH} (\S+), (\S+)", rest):
        assert match[1] in COMPARE, line
        width = int(match[2])
        return f".cmp {d} .{match[1]} {operand(match[3], width)} {operand(match[4], width)}"
    if match := re.fullmatch(r"zext i\d+ (\S+) to i\d+", rest):
        return f".zext {d} {operand(match[1])}"
    if match := re.fullmatch(rf"trunc i\d+ (\S+) to {WIDTH}", rest):
        return f".trunc {d} {match[2]} {operand(match[1])}"
    if match := re.fullmatch(rf"select i1 (\S+), {WIDTH} (\S+), i\d+ (\S+)", rest):
        width = int(match[2])
        return f".select {d} {operand(match[1])} {operand(match[3], width)} {operand(match[4], width)}"
    if match := re.fullmatch(r"extractelement <\d+ x i\d+> (\S+), i64 (\d+)", rest):
        return f".extract {d} {operand(match[1])} {match[2]}"
    if match := re.fullmatch(r"getelementptr inbounds (i\d+), i\d+ addrspace\(\d\)\* (\S+), i64 (\S+)", rest):
        return f".gep {d} {operand(match[2])} {SIZES[match[1]]} {operand(match[3], 64)}"
    if match := re.fullmatch(r"getelementptr inbounds \[(\d+) x (i\d+)\], \[\1 x \2\]\* (\S+), i64 0, i64 (\S+)", rest):
        return f".gep {d} {operand(match[3])} {SIZES[match[2]]} {operand(match[4], 64)}"
    if match := re.fullmatch(r"load (i\d+), i\d+(?: addrspace\(\d\))?\* (\S+), align (\d+)", rest):
        assert SIZES[match[1]] == int(match[3]), line
        return f".load {d} {match[3]} {operand(match[2])}"
    raise AssertionError(f"unknown instruction: {line}")


def terminator(line):
    line = re.sub(r", !.*$", "", line)
    if line == "ret void":
        return ".ret"
    if match := re.fullmatch(r"br label %(\d+)", line):
        return f".br {match[1]}"
    if match := re.fullmatch(r"br i1 (\S+), label %(\d+), label %(\d+)", line):
        return f".cond {operand(match[1])} {match[2]} {match[3]}"
    return None


def phi(line):
    match = re.fullmatch(rf"%(\d+) = phi {WIDTH} (.*)", line)
    if not match:
        return None
    width = int(match[2])
    sources = re.findall(r"\[ (\S+), %(\d+) \]", match[3])
    assert len(sources) == match[3].count("["), line
    return f"({match[1]}, [{', '.join(f'({block}, {operand(value, width)})' for value, block in sources)}])"


def translate(name, library, symbol):
    text = subprocess.run(
        ["xcrun", "metal-objdump", "--disassemble", library], check=True, capture_output=True, text=True
    ).stdout
    match = re.search(rf"^define void @{re.escape(symbol)}\(([^\n]*)\)[^\n]*{{\n(.*?)^}}", text, re.M | re.S)
    assert match, f"{symbol} not found in {library}"
    arguments = re.findall(r"%(\d+)(?=,|$)", match[1])
    blocks, label = {}, str(len(arguments))
    private = []
    blocks[label] = ([], [], [])
    for line in match[2].splitlines():
        line = re.sub(r", ![a-zA-Z.]+ !.*$", "", line.strip())  # metadata
        if header := re.match(r"(\d+):", line):
            label = header[1]
            blocks[label] = ([], [], [])
        elif alloca := re.fullmatch(r"%(\d+) = alloca \[(\d+) x (i\d+)\], align \d+", line):
            private.append((alloca[1], int(alloca[2]) * SIZES[alloca[3]]))
        elif re.search(r"@llvm\.(lifetime|dbg)\.|= bitcast \[\d+ x i\d+\]\* %\d+ to i8\*$", line):
            pass  # Debug information, and marks where private memory is in use. The cast is only for these marks: `i8*` is not used otherwise.
        elif line:
            phis, body, term = blocks[label]
            assert not term, f"code after the end of block {label}"
            if value := phi(line):
                phis.append(value)
            elif value := terminator(line):
                term.append(value)
            else:
                body.append(instruction(line))
    for phis, body, term in blocks.values():
        named = re.findall(r"\.br (\d+)|\.cond \(.*?\) (\d+) (\d+)", term[0]) + re.findall(r"[\[ ]\((\d+), \(\.", " ".join(phis))
        for target in (x for item in named for x in ([item] if isinstance(item, str) else item) if x):
            assert target in blocks, f"{symbol}: no block {target}"
    lines = [
        "-- Generated by extract.py from the compiled kernel. Do not edit.",
        "import UzuAir.Ir",
        "namespace UzuAir.Kernels",
        "",
        f"/-- `{symbol}`, entered at block {len(arguments)} with its {len(arguments)} arguments in registers 0 and up."
        + "".join(f"\nRegister {d} points to {size} bytes of memory private to the thread." for d, size in private)
        + " -/",
        f"def {name[0].lower() + name[1:]} : Fn",
    ]
    for label, (phis, body, term) in blocks.items():
        lines.append(f"  | {label} => {{")
        lines.append(f"    phis := [{', '.join(phis)}]")
        lines.append("    body := [" + ("\n      " + ",\n      ".join(body) if body else "") + "]")
        lines.append(f"    term := {term[0]} }}")
    # No such block: a load through a number has no step, so a thread that came here would count as failed.
    lines += ["  | _ => { phis := [], body := [.load 0 1 (.lit 0)], term := .ret }", "", "end UzuAir.Kernels", ""]
    return "\n".join(lines)


def main():
    metal, check = pathlib.Path(sys.argv[1]), "--check" in sys.argv[2:]
    out = pathlib.Path(__file__).parent / "Kernels"
    out.mkdir(exist_ok=True)
    failed = False
    for name, (library, symbol) in KERNELS.items():
        text, path = translate(name, metal / library, symbol), out / f"{name}.lean"
        if not check:
            path.write_text(text)
        elif path.read_text() != text:
            print(f"{path} differs from the compiled kernel")
            failed = True
    sys.exit(failed)


if __name__ == "__main__":
    main()
