#!/usr/bin/env python3
"""Copies compiled Metal kernels into Lean: one file in Kernels/ per kernel below.

    extract.py METAL_DIR           write the files
    extract.py METAL_DIR --check   fail if the committed files differ

METAL_DIR is `out/metal` of a release build of uzu-engine. The script only changes the notation. An instruction it does
not know becomes `other`, which stops the thread that meets it, so it cannot be overlooked in a proof. Metadata and
attributes carry no behaviour the model has, so they are dropped.
"""
import concurrent.futures
import pathlib
import re
import struct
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
    "TensorAddBias": ("tensor_add_bias/tensor_add_bias.shard1.metallib", "_D13TensorAddBiasS5VfloatS5Vfloat"),
    "TensorAddScale": ("tensor_add_scale/tensor_add_scale.metallib", "_D14TensorAddScaleS5Vfloat"),
    "GatedResidualExpand": ("gated_residual/gated_residual_expand.metallib", "_D19GatedResidualExpand"),
    "GatherVocabularyLogits": ("embedding/vocabulary.metallib", "_D22GatherVocabularyLogitsS5Vfloat"),
    "GemmSplitKReduce": ("matmul/gemm/gemm_split_k_reduce.metallib", "_D16GemmSplitKReduceS5VfloatS5Vfloat"),
    "MapTokenIds": ("embedding/vocabulary.metallib", "_D11MapTokenIds"),
    "LogitTransform": ("logit_transform/logit_transform.metallib", "_D14LogitTransformS5Vfloat"),
    "PoolingMean": ("pooling/pooling.metallib", "_D11PoolingMeanS5Vfloat"),
    "ShortConvPack": ("short_conv/short_conv.shard0.metallib", "_D13ShortConvPackS5Vfloat"),
    "PrepareDraftBlocks": ("attention/prepare_draft_blocks.metallib", "_D18PrepareDraftBlocks"),
}
BINARY = {"add", "sub", "mul", "udiv", "urem", "and", "or", "xor", "shl", "lshr"}
CALLS = {
    "air.min.u": "umin",
    "air.max.u": "umax",
    "air.min.s": "smin",
    "air.max.s": "smax",
    "llvm.usub.sat": "usubSat",
    "llvm.umin": "umin",
    "llvm.umax": "umax",
    "llvm.smin": "smin",
    "llvm.smax": "smax",
}
COMPARE = {"eq", "ne", "ult", "ule", "ugt", "uge"}
SIGNED_COMPARE = {"slt", "sle", "sgt", "sge"}
FLOATS = {"half": ("16", 16), "bfloat": ("bf16", 16), "float": ("32", 32)}
FAST = r"(?: (?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn))*"
# Function constant number i is register CONSTANTS + i.
CONSTANTS = 9000
# The address of an array or structure inside a larger one takes more than one step. The steps before the last one go
# to registers from here on.
STEPS = 10000
# No instruction writes this register, so it holds the undefined value.
UNDEFINED = 8999


class Unknown(Exception):
    pass


# Types. ("int", bits), ("float", name), ("vec", lanes, type), ("array", count, type), ("struct", name), ("ptr", type).


def parse_type(text):
    """The type `text` starts with, and the text after it."""
    text = text.lstrip()
    if match := re.match(r"i(\d+)", text):
        kind, rest = ("int", int(match[1])), text[match.end() :]
    elif match := re.match(r"half|bfloat|float", text):
        kind, rest = ("float", match[0]), text[match.end() :]
    elif match := re.match(r"([<\[])(\d+) x ", text):
        inner, rest = parse_type(text[match.end() :])
        kind, rest = ("vec" if match[1] == "<" else "array", int(match[2]), inner), rest[1:]
    elif match := re.match(r'%(?:"[^"]+"|[A-Za-z][\w.:]*)', text):
        kind, rest = ("struct", match[0]), text[match.end() :]
    else:
        raise Unknown(text)
    while match := re.match(r"(?: addrspace\(\d+\))?\*", rest):
        kind, rest = ("ptr", kind), rest[match.end() :]
    return kind, rest.lstrip()


def size_align(kind, structs):
    if kind[0] == "int":
        size = {1: 1, 8: 1, 16: 2, 32: 4, 64: 8}[kind[1]]
        return size, size
    if kind[0] == "float":
        size = FLOATS[kind[1]][1] // 8
        return size, size
    if kind[0] == "vec":
        size = size_align(kind[2], structs)[0] * {2: 2, 3: 4, 4: 4, 8: 8, 16: 16}[kind[1]]
        return size, size
    if kind[0] == "array":
        size, align = size_align(kind[2], structs)
        return size * kind[1], align
    if kind[0] == "struct":
        offsets, size, align = layout(kind, structs)
        return size, align
    raise Unknown(str(kind))


def layout(kind, structs):
    offset, offsets, most = 0, [], 1
    for field in structs[kind[1]]:
        size, align = size_align(field, structs)
        offset = -(-offset // align) * align
        offsets.append(offset)
        offset += size
        most = max(most, align)
    return offsets, -(-offset // most) * most, most


def float_bits(text, name):
    """The bits of a constant. LLVM writes a `float` as a decimal or as the 64 bits of the same number as a double."""
    if match := re.fullmatch(r"0x[RH]([0-9A-F]{4})", text):
        return int(match[1], 16)
    if match := re.fullmatch(r"0x([0-9A-F]{1,16})", text):
        value = struct.unpack(">d", int(match[1], 16).to_bytes(8, "big"))[0]
    elif re.fullmatch(r"-?\d+\.\d+(e[+-]\d+)?", text):
        value = float(text)
    else:
        raise Unknown(text)
    if name != "float":
        raise Unknown(text)
    return int.from_bytes(struct.pack(">f", value), "big")


def scalar(text, kind):
    if kind[0] == "float":
        return float_bits(text, kind[1])
    if text in ("true", "false"):
        return int(text == "true")
    if not re.fullmatch(r"-?\d+", text):
        raise Unknown(text)
    return int(text) % 2 ** kind[1]


def operand(text, kind):
    text = text.strip()
    if match := re.fullmatch(r"%(\d+)", text):
        return f"(.reg {match[1]})"
    if kind[0] == "vec":
        if text in ("undef", "poison"):
            return "(.lanes [])"
        if text == "zeroinitializer":
            return f"(.lanes [{', '.join(['0'] * kind[1])}])"
        raise Unknown(text)
    if kind[0] in ("int", "float"):
        if text in ("undef", "poison"):
            return f"(.reg {UNDEFINED})"
        return f"(.lit {scalar(text, kind)})"
    raise Unknown(text)


def element(kind):
    return kind[2] if kind[0] == "vec" else kind


def suffix(kind):
    return FLOATS[element(kind)[1]][0]


def split(text):
    """Splits at commas that are not inside brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += c in "<[({"
        depth -= c in ">])}"
        if c == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return [part.strip() for part in [*parts, text[start:]]]


def address(d, rest, structs):
    """`getelementptr`: each index adds itself times the size of what it skips."""
    first, pointer, *indices = split(rest)
    kind, tail = parse_type(first)
    assert not tail
    _, base = parse_type(pointer)
    steps = []
    for i, index in enumerate(indices):
        of, value = parse_type(index)
        if of[0] != "int":
            raise Unknown(index)
        if i == 0:
            stride = size_align(kind, structs)[0]
        elif kind[0] == "struct":
            field = scalar(value, of)
            steps.append((1, f"(.lit {layout(kind, structs)[0][field]})"))
            kind = structs[kind[1]][field]
            continue
        else:
            kind = kind[2]
            stride = size_align(kind, structs)[0]
        if value.startswith("%") and of[1] != 64:
            raise Unknown(index)
        steps.append((stride, operand(value, ("int", 64))))
    # A step by nothing is left out, unless it is the only one.
    steps = [s for s in steps if s[1] != "(.lit 0)"] or steps[:1]
    at, lines = operand(base, ("ptr",)), []
    for i, (stride, value) in enumerate(steps):
        to = int(d) if i == len(steps) - 1 else STEPS + 10 * int(d) + i
        lines.append(f".gep {to} {at} {stride} {value}")
        at = f"(.reg {to})"
    return lines


def memory(kind, align, structs):
    """What a load or store of `kind` touches: bytes of a lane, and lanes and alignment of a vector."""
    lane = size_align(element(kind), structs)[0]
    if element(kind) == ("int", 1) or kind[0] not in ("int", "float", "vec"):
        raise Unknown(str(kind))
    if kind[0] == "vec":
        return lane, kind[1], int(align)
    if int(align) != lane:
        raise Unknown(f"align {align}")
    return lane, None, None


def instruction(line, structs, constants):
    if re.fullmatch(r"tail call void @air\.wg\.barrier\(i32 (\d+), i32 \d+, i32 \d+\)", line):
        return [f".barrier {re.search(r'i32 (\d+)', line)[1]}"]
    if line.startswith("store "):
        value, pointer, align = split(line[6:])
        kind, value = parse_type(value)
        _, pointer = parse_type(pointer)
        lane, lanes, align = memory(kind, align.removeprefix("align "), structs)
        value, pointer = operand(value, kind), operand(pointer, ("ptr",))
        return [f".store {lane} {value} {pointer}" if lanes is None else f".storeVec {lane} {lanes} {align} {value} {pointer}"]
    match = re.fullmatch(r"%(\d+) = (.*)", line)
    if not match:
        raise Unknown(line)
    d, rest = match[1], match[2]
    word = rest.split(" ", 1)[0]
    if match := re.fullmatch(r"(\w+)((?: (?:nuw|nsw|exact))*) (i\d+) (\S+), (\S+)", rest):
        kind = parse_type(match[3])[0]
        width = kind[1]
        values = f"{operand(match[4], kind)} {operand(match[5], kind)}"
        if match[1] in BINARY and not match[2]:
            return [f".bin {d} .{match[1]} {width} {values}"]
        if match[1] == "lshr" and match[2] == " exact":
            return [f".bin {d} .lshrExact {width} {values}"]
        if match[1] in ("add", "mul", "shl") and match[2] in (" nuw", " nuw nsw"):
            return [f".nowrap {d} .{match[1]} {width - ('nsw' in match[2])} {values}"]
        if match[1] in ("add", "sub", "mul") and match[2] == " nsw":
            return [f".signedNowrap {d} .{match[1]} {width} {values}"]
    if match := re.fullmatch(rf"(fadd|fsub|fmul|fdiv){FAST} (.*)", rest):
        kind, values = parse_type(match[2])
        a, b = split(values)
        return [f'.float {d} "{match[1]}.{suffix(kind)}" [{operand(a, kind)}, {operand(b, kind)}]']
    if match := re.fullmatch(rf"fneg{FAST} (.*)", rest):
        kind, value = parse_type(match[1])
        return [f'.float {d} "fneg.{suffix(kind)}" [{operand(value, kind)}]']
    if match := re.fullmatch(rf"fcmp{FAST} (\w+) (.*)", rest):
        kind, values = parse_type(match[2])
        if kind[0] != "float":
            raise Unknown(line)
        a, b = split(values)
        return [f'.fcmp {d} "fcmp.{match[1]}.{suffix(kind)}" {operand(a, kind)} {operand(b, kind)}']
    if match := re.fullmatch(rf"(?:tail )?call{FAST} .*?@([\w.]+)\((.*)\)", rest):
        arguments = [parse_type(part) for part in split(match[2])]
        name = re.sub(r"\.i\d+$", "", match[1])
        if name in CALLS and arguments[0][0][0] == "int":
            kind = arguments[0][0]
            return [f".bin {d} .{CALLS[name]} {kind[1]} " + " ".join(operand(v, k) for k, v in arguments)]
        if name.startswith("air.convert.f."):
            to = parse_type(re.match(rf"(?:tail )?call{FAST} (.*)", rest)[1])[0]
            ((kind, value),) = arguments
            of = suffix(kind) if element(kind)[0] == "float" else re.search(r"\.[us]\.(?:v\d+)?i\d+$", match[1])[0][1:]
            of = re.sub(r"v\d+", "", of)
            return [f'.float {d} "convert.{of}.{suffix(to)}" [{operand(value, kind)}]']
        if match := re.fullmatch(r"air\.((?:fast_)?(?:tanh|sqrt|exp|log|fabs|fma|rint|floor|fmin|fmax|clamp))\.\w+", name):
            values = ", ".join(operand(v, k) for k, v in arguments)
            return [f'.float {d} "{match[1]}.{suffix(arguments[0][0])}" [{values}]']
        raise Unknown(line)
    if match := re.fullmatch(r"icmp (\w+) (i\d+) (\S+), (\S+)", rest):
        kind = parse_type(match[2])[0]
        values = f"{operand(match[3], kind)} {operand(match[4], kind)}"
        if match[1] in COMPARE:
            return [f".cmp {d} .{match[1]} {values}"]
        if match[1] in SIGNED_COMPARE:
            return [f".scmp {d} .{match[1]} {kind[1]} {values}"]
    if match := re.fullmatch(r"(zext|trunc|sext) i(\d+) (\S+) to i(\d+)", rest):
        value = operand(match[3], ("int", int(match[2])))
        return [
            {
                "zext": f".zext {d} {value}",
                "trunc": f".trunc {d} {match[4]} {value}",
                "sext": f".sext {d} {match[2]} {match[4]} {value}",
            }[match[1]]
        ]
    if match := re.fullmatch(r"(?:fpext|fptrunc) (.*) to (.*)", rest):
        kind, value = parse_type(match[1])
        return [f'.float {d} "convert.{suffix(kind)}.{suffix(parse_type(match[2])[0])}" [{operand(value, kind)}]']
    if match := re.fullmatch(rf"select{FAST} i1 (\S+), (.*)", rest):
        a, b = split(match[2])
        (kind, a), (_, b) = parse_type(a), parse_type(b)
        return [f".select {d} {operand(match[1], ('int', 1))} {operand(a, kind)} {operand(b, kind)}"]
    if word == "extractelement":
        (kind, value), (of, index) = (parse_type(part) for part in split(rest[15:]))
        return [f".extract {d} {operand(value, kind)} {scalar(index, of)}"]
    if word == "insertelement":
        (kind, value), (lane, x), (of, index) = (parse_type(part) for part in split(rest[14:]))
        return [f".insert {d} {operand(value, kind)} {operand(x, lane)} {scalar(index, of)}"]
    if word == "shufflevector":
        (kind, a), (_, b), (of, mask) = (parse_type(part) for part in split(rest[14:]))
        if b not in ("undef", "poison"):
            raise Unknown(line)
        lanes = [0] * of[1] if mask == "zeroinitializer" else [int(x.split()[1]) for x in split(mask[1:-1])]
        return [f".shuffle {d} {operand(a, kind)} {lanes}"]
    if match := re.fullmatch(r"getelementptr inbounds (.*)", rest):
        return address(d, match[1], structs)
    if word == "load":
        first, pointer, align = split(rest[5:])
        kind = parse_type(first)[0]
        _, pointer = parse_type(pointer)
        if pointer.startswith("@"):
            if pointer not in constants:
                raise Unknown(line)
            return [f".mov {d} (.reg {CONSTANTS + constants[pointer]})"]
        lane, lanes, align = memory(kind, align.removeprefix("align "), structs)
        pointer = operand(pointer, ("ptr",))
        return [f".load {d} {lane} {pointer}" if lanes is None else f".loadVec {d} {lane} {lanes} {align} {pointer}"]
    if word == "freeze":
        kind, value = parse_type(rest[7:])
        return [f".mov {d} {operand(value, kind)}"]
    if match := re.fullmatch(r"bitcast (.*) to (.*)", rest):
        kind, value = parse_type(match[1])
        to = parse_type(match[2])[0]
        same = kind[0] == to[0] == "ptr" or (
            kind[0] != "ptr" != to[0]
            and (kind[0] == "vec") == (to[0] == "vec")
            and kind[1:2] * (kind[0] == "vec") == to[1:2] * (to[0] == "vec")
            and size_align(kind, structs) == size_align(to, structs)
        )
        if same:
            return [f".mov {d} {operand(value, kind)}"]
    raise Unknown(line)


def terminator(line):
    if line == "ret void":
        return ".ret"
    if match := re.fullmatch(r"br label %(\d+)", line):
        return f".br {match[1]}"
    if match := re.fullmatch(r"br i1 (\S+), label %(\d+), label %(\d+)", line):
        return f".cond {operand(match[1], ('int', 1))} {match[2]} {match[3]}"
    return None


def phi(line):
    match = re.fullmatch(rf"%(\d+) = phi{FAST} (.*)", line)
    if not match:
        return None
    kind, text = parse_type(match[2])
    sources = [re.fullmatch(r"\[ (.*), %(\d+) \]", part) for part in split(text)]
    return f"({match[1]}, [{', '.join(f'({source[2]}, {operand(source[1], kind)})' for source in sources)}])"


def clean(body):
    lines = []
    for line in body.splitlines():
        line = re.sub(r"^(\d+):.*", r"\1:", line.strip())
        line = re.sub(r", ![a-zA-Z.]+ !.*$", "", line)  # metadata
        line = re.sub(r" #\d+$", "", line)
        if line:
            lines.append(line)
    return lines


def function(text, name):
    """The number of arguments and the lines of a function."""
    match = re.search(rf"^define [^\n@]*void @{re.escape(name)}\(([^\n]*)\)[^\n]*{{\n(.*?)^}}", text, re.M | re.S)
    assert match, f"{name} not found"
    return len(re.findall(r"%(\d+)(?=,|$)", match[1])), clean(match[2])


def inline(text, count, lines):
    """A kernel that only passes its arguments on: appends the function it ends with. Its registers and blocks get the
    numbers after the kernel's own."""
    if len(lines) < 2 or lines[-1] != "ret void":
        return lines
    match = re.fullmatch(r"(?:tail )?call fastcc void @(\w+)\((.*)\)", lines[-2])
    if not match:
        return lines
    parameters, inner = function(text, match[1])
    used = max([count, *(int(x) for line in lines for x in re.findall(r"^%(\d+) =|^(\d+):", line) for x in x if x)]) + 1
    arguments = []
    for i, part in enumerate(split(match[2])):
        kind, value = parse_type(part)
        value = value.split(" ")[-1]
        arguments.append(f"MOVE {used + i} {operand(value, kind)}")
    assert len(arguments) == parameters
    moved = [re.sub(r"%(\d+)", lambda m: f"%{int(m[1]) + used}", re.sub(r"^(\d+):", lambda m: f"{int(m[1]) + used}:", line)) for line in inner]
    return [*lines[:-2], *arguments, f"br label %{used + parameters}", f"{used + parameters}:", *moved]


def function_constants(text):
    """Names of the variables that hold a function constant unchanged, with its number."""
    match = re.search(r"^define internal void @_GLOBAL__sub_I_[^\n]*\n(.*?)^}", text, re.M | re.S)
    found, loaded = {}, {}
    for line in clean(match[1]) if match else []:
        if match := re.fullmatch(r"%(\d+) = load \w+, \w+ addrspace\(2\)\* @\S*\.MTL_FC_INIT_(\d+)_\w+, align \d+(, !.*)?", line):
            loaded[match[1]] = int(match[2])
        elif match := re.fullmatch(r"store \w+ %(\d+), \w+ addrspace\(2\)\* (@\S+), align \d+", line):
            if match[1] in loaded:
                found[match[2]] = loaded[match[1]]
    return found


def translate(name, library, symbol):
    text = subprocess.run(
        ["xcrun", "metal-objdump", "--disassemble", library], check=True, capture_output=True, text=True
    ).stdout
    # A library holds one module per kernel. The module of this kernel is where its definition is.
    modules = re.split(r"(?m)^(?=target datalayout|source_filename|; ModuleID)", text)
    (module,) = [m for m in modules if f"void @{symbol}(" in m and re.search(rf"^define void @{symbol}\(", m, re.M)]
    structs = {
        m[1]: [parse_type(field)[0] for field in split(m[2])]
        for m in re.finditer(r'^(%(?:"[^"]+"|[\w.:]+)) = type \{ (.*) \}$', module, re.M)
        if not re.search(r"opaque|\{|i1\b|\*", m[2])
    }
    constants = function_constants(module)
    count, lines = function(module, symbol)
    lines = inline(module, count, lines)
    blocks, label = {}, str(count)
    private, other = [], 0
    blocks[label] = ([], [], [])
    for line in lines:
        if header := re.match(r"(\d+):$", line):
            label = header[1]
            blocks[label] = ([], [], [])
            continue
        phis, body, term = blocks[label]
        if alloca := re.fullmatch(r"%(\d+) = alloca (.*), align \d+", line):
            private.append((alloca[1], size_align(parse_type(alloca[2])[0], structs)[0]))
        elif re.search(r"@llvm\.(lifetime|dbg)\.|= bitcast (\[\d+ x i\d+\]|<\d+ x float>)\* %\d+ to i8\*$", line):
            # Debug information, and marks where private memory is in use. The cast is only for these marks: `i8*` is
            # not used otherwise.
            pass
        elif term:
            raise AssertionError(f"code after the end of block {label}")
        elif value := phi(line):
            phis.append(value)
        elif value := terminator(line):
            term.append(value)
        elif line.startswith("MOVE "):
            body.append(f".mov {line[5:]}")
        elif line == "unreachable" or line.startswith("switch "):
            body.append(f'.other "{line.split(" ")[0]}"')
            term.append(".ret")
            other += 1
        else:
            try:
                body += instruction(line, structs, constants)
            except Unknown:
                called = re.search(r"@([\w.]+)", line)
                what = called[1] if called else re.sub(r"^%\d+ = ", "", line).split(" ")[0]
                body.append(f'.other "{what}"')
                other += 1
    for phis, body, term in blocks.values():
        named = re.findall(r"\.br (\d+)|\.cond \(.*?\) (\d+) (\d+)", term[0]) + re.findall(r"[\[ ]\((\d+), \(\.", " ".join(phis))
        for target in (x for item in named for x in ([item] if isinstance(item, str) else item) if x):
            assert target in blocks, f"{symbol}: no block {target}"
    notes = "".join(f"\nRegister {d} points to {size} bytes of memory private to the thread." for d, size in private)
    if constants:
        numbers = sorted(set(constants.values()))
        notes += f"\nFunction constants {', '.join(map(str, numbers))} are in registers {CONSTANTS} and up."
    if other:
        notes += f"\nNot modelled: {other} instructions."
    result = [
        "-- Generated by extract.py from the compiled kernel. Do not edit.",
        "import UzuAir.Ir",
        "namespace UzuAir.Kernels",
        "",
        f"/-- `{symbol}`, entered at block {count} with its {count} arguments in registers 0 and up.{notes} -/",
        f"def {name[0].lower() + name[1:]} : Fn",
    ]
    for label, (phis, body, term) in blocks.items():
        result.append(f"  | {label} => {{")
        result.append(f"    phis := [{', '.join(phis)}]")
        result.append("    body := [" + ("\n      " + ",\n      ".join(body) if body else "") + "]")
        result.append(f"    term := {term[0]} }}")
    # No such block: a load through a number has no step, so a thread that came here would count as failed.
    result += ["  | _ => { phis := [], body := [.load 0 1 (.lit 0)], term := .ret }", "", "end UzuAir.Kernels", ""]
    return "\n".join(result)


def main():
    metal, check = pathlib.Path(sys.argv[1]), "--check" in sys.argv[2:]
    out = pathlib.Path(__file__).parent / "Kernels"
    out.mkdir(exist_ok=True)
    failed = False
    with concurrent.futures.ThreadPoolExecutor() as pool:
        texts = pool.map(lambda item: translate(item[0], metal / item[1][0], item[1][1]), KERNELS.items())
        for name, text in zip(KERNELS, texts):
            path = out / f"{name}.lean"
            if not check:
                path.write_text(text)
            elif path.read_text() != text:
                print(f"{path} differs from the compiled kernel")
                failed = True
    sys.exit(failed)


if __name__ == "__main__":
    main()
