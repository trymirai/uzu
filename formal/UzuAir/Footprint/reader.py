"""Reads compiled kernels: the stores to the output, with the arithmetic of their addresses and the conditions under
which they happen. This part is trusted, like extract.py.

A kernel is taken apart by the Metal toolchain itself: functions are inlined, and structures and vectors in thread
memory are replaced by registers. What this file does not know becomes `any`, which only makes a proof harder.
"""
import pathlib
import re
import subprocess
import sys

sys.setrecursionlimit(100000)
REGISTER = r"%[\w.]+"
LABEL = r'%("[^"]*"|[^\s,\]]+)'
FOLDERS = ("matmul/gemm", "matmul/gemv", "activation_transform")
PASSES = "function(sroa,scalarizer,early-cse,adce)"
OUTPUTS = {"d", "output", "fp_out"}
HEADER = "crates/uzu-engine/src/backends/metal/kernel/generated/matmul.h"
SIZES = {"bfloat": 2, "half": 2, "float": 4, "i8": 1, "i16": 2, "i32": 4}
# The quantities that addresses and conditions speak of, by the names they have in the kernels. They are the first
# nodes of every store, in this order.
SYMBOLS = [
    ("rows", "params.M", "batch_size", "m", "token_count"),
    ("columns", "params.N", "out_vec_size", "n", "row_count", "element_count"),
    ("stride", "params.leading_dimension_d", "output_row_stride", "output_stride", "row_stride"),
    ("group_x", "group_idx.x"),
    ("group_y", "group_idx.y"),
    ("group_z", "group_idx.z"),
    ("lane", "simd_lane_idx"),
    ("simd_group", "simd_group_idx"),
    ("thread_x", "thread_idx.x"),
    ("thread_y", "thread_idx.y"),
    ("groups_per_row", "params.threadgroups_per_row"),
    ("groups_per_column", "params.threadgroups_per_column"),
    ("alignment", "constant.alignment.0"),
    ("half_m", "constant.half_m"),
    ("partition_count", "partition_count"),
    ("output_transform", "constant.output_transform.0"),
    ("full_tile", "constant.full_tile"),
    ("layout", "constant.gemm_b_layout"),
    ("gathered", "constant.gathered"),
    ("panel_size", "constant.panel_size"),
    ("operation", "constant.ops"),
    ("in_place", "constant.in_place"),
    # The columns with those that fill up the last group of 32. No kernel knows it.
    ("padded",),
]
NUMBER = {name: number for number, names in enumerate(SYMBOLS) for name in names}
CALLS = {
    "min.u": "umin",
    "max.u": "umax",
    "min.s": "smin",
    "max.s": "smax",
    "usub.sat": "usubSat",
    "umin": "umin",
    "umax": "umax",
    "smin": "smin",
    "smax": "smax",
}


def read_fields():
    """The fields of the parameter structures, from the generated header."""
    text = (pathlib.Path(__file__).resolve().parents[3] / HEADER).read_text()
    structures = re.findall(r"typedef struct \{(.*?)\} (\w+);", text, re.S)
    return {name: dict(enumerate(re.findall(r"(\w+);", body))) for body, name in structures}


FIELDS = read_fields()


class Unknown(Exception):
    pass


# Kernels as text


def disassemble(library):
    text = subprocess.run(
        ["xcrun", "metal-objdump", "--disassemble", str(library)], check=True, capture_output=True, text=True
    ).stdout
    found = []
    for module in re.split(r"(?m)^(?=source_filename|; ModuleID)", text):
        module = re.split(r"(?m)^0x[0-9a-f]+ -- ", module)[0]
        found += [(name, module) for name in re.findall(r"^define void @(_D\w+)\(", module, re.M)]
    return found


def optimize(module, passes):
    return subprocess.run(
        ["xcrun", "metal-opt", "-S", f"-passes={passes}", "-", "-o", "-"],
        input=module,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def flatten(name, module):
    """One function without structures in thread memory, as far as the toolchain can do it."""
    module = re.sub(r"\bnoinline\b", "", module)
    module = re.sub(
        r"(?m)^(define internal fastcc [^\n]*?)( local_unnamed_addr)? (#\d+)", r"\1\2 alwaysinline \3", module
    )
    module = optimize(module, f"always-inline,{PASSES}")
    for _ in range(3):
        module, changed = forward_fields(name, module)
        if not changed:
            break
        module = optimize(module, PASSES)
    if "GemmTrellisDecode" in name:
        # This kernel keeps what it knows about its four rows in an array.
        module = optimize(module, f"function(loop(loop-rotate,indvars,loop-unroll-full)),{PASSES}")
    return module


def forward_fields(name, text):
    """Replaces a load of a structure's field by the value stored there, if the field is stored once, before every load,
    always at the same constant place, and nothing else can reach it. The toolchain leaves these when an array is next
    to the field."""
    structures = set(re.findall(r'(?m)^\s*(%[\w.]+) = alloca %"?struct', text))
    for line, register, value in re.findall(
        r"(?m)^(\s*(%[\w.]+) = phi [^\[]*\* \[ (%[\w.]+), [^\]]*\](?:, \[ \3, [^\]]*\])*)$", text
    ):
        # The same pointer on every path. The line stays, as the registers are numbered.
        text = re.sub(re.escape(register) + r"(?![\w.])", value, text.replace(line, "\0"))
        text = text.replace("\0", line.replace(f"[ {value},", "[ undef,"))
    if not structures:
        return text, 0
    kernel = Kernel(name, text)
    lines, changed = text.split("\n"), 0
    uses = lambda register, line: re.search(re.escape(register) + r"(?![\w.])", line)
    places = {}
    for line in lines:
        match = re.match(r'\s*(%[\w.]+) = getelementptr inbounds (%(?:"[^"]+"|[\w.]+)), \2\* (%[\w.]+), ([^!]*?)(?:, !.*)?$', line)
        if match and match[3] in structures:
            places[match[1]] = (match[3], tuple(re.findall(r"i\d+ (\S+?)(?:,|$)", match[4])))
    for structure in structures:
        known = {structure, *(register for register, (base, _) in places.items() if base == structure)}
        others = [line for line in lines if uses(structure, line) and line.strip().split(" = ")[0] not in known]
        casts = [re.match(r"\s*(%[\w.]+) = bitcast", line) for line in others]
        if not all(casts):
            continue
        outside = lambda line: "llvm.lifetime" not in line and " = bitcast" not in line
        if any(uses(cast[1], line) and outside(line) for cast in casts for line in lines):
            continue
        fields = {}
        for register, (base, path) in places.items():
            if base == structure:
                fields.setdefault(path[1], []).append((register, path))
        for members in fields.values():
            if len({path for _, path in members}) != 1 or len(members[0][1]) != 2:
                continue
            registers = [register for register, _ in members]
            used = [
                number
                for number, line in enumerate(lines)
                if any(uses(register, line) for register in registers) and line.strip().split(" = ")[0] not in registers
            ]
            stores = [number for number in used if lines[number].strip().startswith("store")]
            loads = [number for number in used if re.match(r"\s*%[\w.]+ = load", lines[number])]
            if len(stores) != 1 or len(stores) + len(loads) != len(used):
                continue
            stored = re.match(r"\s*store (.*?) (\S+), \1\* (%[\w.]+),", lines[stores[0]])
            if not stored:
                continue
            start = kernel.place(lines[stores[0]])
            if not all(kernel.before(start, kernel.place(lines[number])) for number in loads):
                continue
            for number in loads:
                load = re.match(r"(\s*%[\w.]+) = load (.*?), ", lines[number])
                if load[2] == stored[1]:
                    lines[number] = f"{load[1]} = select i1 true, {load[2]} {stored[2]}, {load[2]} {stored[2]}"
                    changed += 1
    return "\n".join(lines), changed


# The control flow


class Kernel:
    def __init__(self, name, text):
        start = text.index(f"\ndefine void @{name}(") + 1
        lines = text[start : text.index("\n}", start)].split("\n")
        self.name, self.blocks, block = name, {}, "entry"
        for line in lines[1:]:
            if match := re.match(r'("[^"]*"|[^\s":]+):', line):
                block = match[1].strip('"')
                self.blocks[block] = []
            elif line.strip():
                self.blocks.setdefault(block, []).append(clean(line))
        self.following = {}
        for block, body in self.blocks.items():
            for number, line in enumerate(body):
                if line.startswith("switch"):
                    body[number:] = [" ".join(body[number:])]
                    break
            self.following[block] = [label.strip('"') for label in re.findall("label " + LABEL, body[-1])]
        self.before_block = {block: [] for block in self.blocks}
        for block, targets in self.following.items():
            for target in targets:
                self.before_block[target].append(block)
        self.find_dominators()
        self.definitions = {}
        for block, body in self.blocks.items():
            for line in body:
                if match := re.match(rf"({REGISTER}) = (.*)", line):
                    self.definitions[match[1]] = (block, match[2])
        # The first block has no name of its own; a phi calls it by a number.
        unnamed = {
            label
            for _, text_ in self.definitions.values()
            if text_.startswith("phi")
            for label in re.findall(r", %(\d+) \]", text_)
            if label not in self.blocks
        }
        for register, (block, text_) in self.definitions.items():
            if text_.startswith("phi"):
                for label in unnamed:
                    text_ = text_.replace(f", %{label} ]", ", %entry ]")
                self.definitions[register] = (block, text_)
        self.names = {}
        if "!air.kernel" in text:
            entry = re.search(rf"^!\d+ = !{{void \([^\n]*@{name}, !\d+, (!\d+)[,}}]", text, re.M)
            metadata = dict(re.findall(r"^(!\d+) = (?:distinct )?!\{(.*)\}$", text, re.M))
            for argument in re.findall(r"!\d+", metadata[entry[1]]):
                if match := re.match(r'i32 (\d+),.*"air.arg_name", !"(\w+)"', metadata[argument]):
                    self.names["%" + match[1]] = match[2]

    def find_dominators(self):
        """The immediate dominator of each block that can be reached."""
        order, seen, stack = [], {"entry"}, [("entry", iter(self.following["entry"]))]
        while stack:
            block, targets = stack[-1]
            for target in targets:
                if target not in seen:
                    seen.add(target)
                    stack.append((target, iter(self.following[target])))
                    break
            else:
                order.append(block)
                stack.pop()
        number = {block: place for place, block in enumerate(order)}
        self.dominator, changed = {"entry": "entry"}, True
        while changed:
            changed = False
            for block in reversed(order[:-1]):
                new = None
                for other in self.before_block[block]:
                    if other in self.dominator:
                        while new is not None and new != other:
                            if number[other] < number[new]:
                                other = self.dominator[other]
                            else:
                                new = self.dominator[new]
                        new = other
                if self.dominator.get(block) != new:
                    self.dominator[block], changed = new, True
        self.chains = {}
        for block in reversed(order):
            self.chains[block] = [block] + (self.chains[self.dominator[block]] if block != "entry" else [])

    def dominates(self, block, other):
        return block in self.chains.get(other, ())

    def place(self, line):
        line = clean(line)
        return next((block, body.index(line)) for block, body in self.blocks.items() if line in body)

    def before(self, place, other):
        """Whether an instruction always runs before another one that runs."""
        if place[0] == other[0]:
            return place[1] < other[1]
        return other[0] not in self.chains or self.dominates(place[0], other[0])

    def edge(self, block, target):
        """The condition of a jump: (register, whether it holds)"""
        match = re.match(rf"br i1 ({REGISTER}), label {LABEL}, label {LABEL}", self.blocks[block][-1])
        if match and match[2] != match[3]:
            return match[1], match[2].strip('"') == target
        match = re.match(rf"switch i(\d+) ({REGISTER}), label {LABEL} \[(.*)\]", self.blocks[block][-1])
        if match:
            cases = [
                (int(value), label.strip('"')) for value, label in re.findall(rf"i\d+ (-?\d+), label {LABEL}", match[4])
            ]
            here = [value for value, label in cases if label == target]
            if match[3].strip('"') != target and len(here) == 1:
                return "switch", (match[2], int(match[1]), here[0])
        return None

    def conditions(self, block, stop=None):
        """What holds whenever `block` runs and is not known at `stop`, a block that dominates it: conditions of jumps, or
        ("merge", block) where paths meet."""
        found = []
        for dominator in self.chains[block]:
            if dominator == stop or dominator == "entry":
                break
            sources = {
                source
                for source in self.before_block[dominator]
                if source in self.chains and not self.dominates(dominator, source)
            }
            if len(sources) == 1:
                condition = self.edge(*sources, dominator)
                found += [condition] if condition else []
            elif sources:
                found.append(("merge", dominator))
        return found[::-1]

    def arrivals(self, source, block, stop):
        """What holds when control goes from `source` to `block`."""
        condition = self.edge(source, block)
        return self.conditions(source, stop) + ([condition] if condition else [])

    def stores(self):
        """(block, type, pointer) of every store to device memory."""
        for block, body in self.blocks.items():
            for line in body:
                match = re.match(r"store (.*?) (\S+), .*addrspace\(1\)\* (%[\w.]+), align \d+", line)
                if match and block in self.chains:
                    yield block, match[1], match[3]


def clean(line):
    return re.sub(r", ![a-z].*", "", line.strip())


# Arithmetic


class Store:
    """The nodes of one store. `known` maps registers to nodes."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.nodes = [("any",)] * len(SYMBOLS)
        self.number = {}
        self.merging = False

    def put(self, *node):
        if node[0] == "cmp" and node[3] == node[4]:
            node = ("lit", int(node[1] in ("eq", "ule", "uge", "sle", "sge")))
        if node[0] == "any" or node not in self.number:
            self.nodes.append(node)
            if node[0] == "any":
                return len(self.nodes) - 1
            self.number[node] = len(self.nodes) - 1
        return self.number[node]

    def symbol(self, name):
        name = name.replace("__dsl_", "")
        if name in NUMBER:
            return NUMBER[name]
        key = ("symbol", name)
        if key not in self.number:
            self.number[key] = self.put("any")
        return self.number[key]

    def literal(self, text, width):
        if text in ("true", "false"):
            return self.put("lit", int(text == "true"))
        if not re.fullmatch(r"-?\d+", text):
            raise Unknown(text)
        return self.put("lit", int(text) % 2**width)

    def value(self, text, width, known):
        if not text.startswith("%"):
            return self.literal(text, width)
        if text not in known:
            if text not in self.kernel.definitions:
                known[text] = self.symbol(self.kernel.names[text])
            else:
                known[text] = self.put("any")
                try:
                    known[text] = self.operation(text, known)
                except Unknown:
                    pass
        return known[text]

    def constant(self, pointer):
        """A parameter or a function constant."""
        if pointer.startswith("@"):
            return self.symbol("constant." + re.sub(r"^@_ZL\d+__dsl_(typed|specialize)_[A-Za-z]+?_", "", pointer))
        if pointer not in self.kernel.definitions:
            return self.symbol(self.kernel.names[pointer])
        match = re.match(
            r'getelementptr inbounds %"?[\w.:]*?(\w+)"?, .* addrspace\(2\)\* (%\w+), i64 0, i32 (\d+)$',
            self.kernel.definitions[pointer][1],
        )
        if match and match[2] in self.kernel.names:
            fields = FIELDS.get(match[1], {})
            return self.symbol("params." + fields.get(int(match[3]), f"{self.kernel.names[match[2]]}.{match[3]}"))
        raise Unknown(pointer)

    def operation(self, register, known):
        text = re.sub(r" #\d+$", "", self.kernel.definitions[register][1])
        value = lambda operand, width: self.value(operand, int(width), known)
        if text.startswith("phi"):
            return self.phi(register, known)
        if match := re.match(
            r"(add|sub|mul|shl|lshr|ashr|and|or|xor|udiv|urem|sdiv|srem)(?: \w+)*? i(\d+) (\S+), (\S+)$", text
        ):
            return self.put("bin", match[1], int(match[2]), value(match[3], match[2]), value(match[4], match[2]))
        if match := re.match(r"icmp (\w+) i(\d+) (\S+), (\S+)$", text):
            return self.put("cmp", match[1], int(match[2]), value(match[3], match[2]), value(match[4], match[2]))
        if match := re.match(r"(zext|sext|trunc) i(\d+) (\S+) to i(\d+)$", text):
            inner = value(match[3], match[2])
            return inner if match[1] == "zext" else self.put(match[1], int(match[2]), int(match[4]), inner)
        if match := re.match(r"select i1 (\S+), i(\d+) (\S+), i\d+ (\S+)$", text):
            return self.put("sel", value(match[1], 1), value(match[3], match[2]), value(match[4], match[2]))
        if match := re.match(r"extractelement <\d+ x i\d+> (%\w+), i\d+ (\d+)$", text):
            if match[1] not in self.kernel.definitions:
                return self.symbol(f"{self.kernel.names[match[1]]}.{'xyz'[int(match[2])]}")
        if match := re.match(r"(?:tail )?call i(\d+) @(?:air|llvm)\.([a-z.]+?)\.\w+\(i\d+ (\S+), i\d+ (\S+)\)$", text):
            if match[2] in CALLS:
                return self.put(
                    "bin", CALLS[match[2]], int(match[1]), value(match[3], match[1]), value(match[4], match[1])
                )
        if match := re.match(r"load i\d+, i\d+ addrspace\(2\)\* (\S+), align \d+$", text):
            return self.constant(match[1])
        if match := re.match(r"freeze i(\d+) (\S+)$", text):
            return value(match[2], match[1])
        raise Unknown(text)

    def certain(self, condition):
        """Whether a condition holds always (True) or never (False), or None."""
        node, holds = condition
        return (self.nodes[node][1] != 0) == holds if self.nodes[node][0] == "lit" else None

    def possible(self, conditions):
        """The conditions of a path without those that always hold, or None if it is never taken."""
        if any(self.certain(condition) is False for condition in conditions):
            return None
        return tuple(dict.fromkeys(condition for condition in conditions if self.certain(condition) is None))

    def add_condition(self, condition, known, conditions):
        """Adds a condition to the list, or nothing if it cannot be expressed."""
        if condition[0] == "merge":
            self.merge(condition[1], known, conditions)
            return
        try:
            if condition[0] == "switch":
                register, width, case = condition[1]
                conditions += self.equals(self.value(register, width, known), width, case % 2**width)
                return
            conditions.append((self.value(condition[0], 1, known), condition[1]))
        except Unknown:
            pass

    def equals(self, node, width, number):
        """Conditions that say that a node is this number. If it is a word of a few flags, there is one for each."""
        found = self.nodes[node]
        mask = self.nodes[found[4]] if found[:2] == ("bin", "and") else ("any",)
        if mask[0] == "lit" and bin(mask[1]).count("1") <= 4 and not number & ~mask[1]:
            bits = [bit for bit in range(width) if mask[1] >> bit & 1]
            return [(self.bit(node, width, bit), bool(number >> bit & 1)) for bit in bits]
        return [(self.put("cmp", "eq", width, node, self.put("lit", number)), True)]

    def bit(self, node, width, bit):
        """A node that is nonzero exactly if this bit of another node is set."""
        found = self.nodes[node]
        literal = lambda other: self.nodes[other][1] if self.nodes[other][0] == "lit" else None
        if found[0] == "lit":
            return self.put("lit", found[1] >> bit & 1)
        if found[0] == "cmp":
            return node if bit == 0 else self.put("lit", 0)
        if found[:2] == ("bin", "and") and literal(found[4]) is not None:
            return self.bit(found[3], width, bit) if literal(found[4]) >> bit & 1 else self.put("lit", 0)
        if found[:2] == ("bin", "or"):
            sides = [self.bit(found[3], width, bit), self.bit(found[4], width, bit)]
            sides = [side for side in sides if literal(side) != 0]
            return self.put("bin", "or", 1, *sides) if len(sides) == 2 else sides[0] if sides else self.put("lit", 0)
        if found[0] == "sel" and literal(found[2]) is not None and literal(found[3]) is not None:
            yes, no = literal(found[2]) >> bit & 1, literal(found[3]) >> bit & 1
            return self.put("lit", yes) if yes == no else found[1] if yes else self.put("bin", "xor", 1, found[1], self.put("lit", 1))
        single = self.put("bin", "and", width, node, self.put("lit", 2**bit))
        return self.put("cmp", "ne", width, single, self.put("lit", 0))

    def inside(self, known, block):
        """The registers that are defined before `block`. Others can have changed since."""
        definitions = self.kernel.definitions
        return {
            register: node
            for register, node in known.items()
            if register not in definitions or self.kernel.dominates(definitions[register][0], block)
        }

    def merge(self, block, known, conditions):
        """One of the paths to the block was taken."""
        if self.merging:
            return
        self.merging = True
        paths = []
        kernel = self.kernel
        for source in dict.fromkeys(kernel.before_block[block]):
            if source in kernel.chains and not kernel.dominates(block, source):
                local, path = self.inside(known, block), []
                for condition in kernel.arrivals(source, block, kernel.dominator[block]):
                    self.add_condition(condition, local, path)
                path = self.possible(path)
                if path is not None and path not in paths:
                    paths.append(path)
        self.merging = False
        flipped = [tuple((node, not holds) for node, holds in path) for path in paths if len(path) == 1]
        if all(paths) and not any(path in paths for path in flipped):
            one = self.put("lit", 1)
            conditions.append((self.put("phi", tuple((path, one) for path in paths)), True))

    def phi(self, register, known):
        """A value that depends on the path. In a loop, `itself` is the value of the round before."""
        kernel = self.kernel
        block, text = kernel.definitions[register]
        width = re.match(r"phi i(\d+) ", text)
        if not width:
            raise Unknown(text)
        width = int(width[1])
        me = self.put("any")
        known[register] = me
        first, again = [], []
        for value, source in re.findall(rf"\[ (\S+), {LABEL} \]", text):
            source = source.strip('"')
            if source not in kernel.chains:
                continue
            local = self.inside({key: node for key, node in known.items() if key != register}, block)
            if not kernel.dominates(block, source):
                path = []
                for condition in kernel.arrivals(source, block, kernel.dominator[block]):
                    self.add_condition(condition, local, path)
                path = self.possible(path)
                if path is not None:
                    first.append((path, self.value(value, width, local)))
            else:
                again.append((value, source, local))
        if not again:
            self.nodes[me] = ("phi", tuple(first))
            return me
        start = first[0][1] if len(first) == 1 and not first[0][0] else None
        loops = [self.step(register, width, start, *back) for back in again]
        steps = {loop[1] for loop in loops if loop[1]}
        if start is not None and len(loops) == 1:
            _, step, end, stops = loops[0]
            if step and end is not None and self.nodes[start][0] == "lit":
                self.nodes[me] = ("count", self.nodes[start][1], step[0], end, width, tuple(stops))
                return me
        first += [loop[0] for loop in loops]
        self.nodes[me] = ("phi", tuple(first))
        return me

    def step(self, register, width, start, value, source, local):
        """One way back to the start of a loop: ((conditions, new value), (step, width of the counter), end, stops).
        The counter moves by a constant `step`. `end` is a value with which the loop is always left, and `stops` are
        values, fixed during the loop, with which it is left too."""
        kernel = self.kernel
        block = kernel.definitions[register][0]
        itself = self.put("any")
        local[register] = itself
        conditions = kernel.arrivals(source, block, block)
        path, stops = [], []
        for condition in conditions:
            self.add_condition(condition, local, path)
        path = self.possible(path) or ()
        for condition, holds in conditions:
            match = condition != "merge" and re.match(
                rf"icmp eq i\d+ {re.escape(register)}, ({REGISTER})$", kernel.definitions.get(condition, ("", ""))[1]
            )
            if match and not holds and self.fixed(match[1], block):
                try:
                    stops.append(self.value(match[1], width, local))
                except Unknown:
                    pass
        try:
            new = self.value(value, width, local)
        except Unknown:
            return (path, self.put("any")), None, None, stops
        step, end = None, None
        found, mask = self.nodes[new], width
        if found[0] == "bin" and found[1] == "and" and self.nodes[found[4]][0] == "lit":
            bits = self.nodes[found[4]][1]
            if bits & (bits + 1) == 0 and bits:
                found, mask = self.nodes[found[3]], bits.bit_length()
        if found[0] == "bin" and found[1] == "add" and found[3] == itself and self.nodes[found[4]][0] == "lit":
            step = (self.nodes[found[4]][1], mask)
            if start is not None:
                self.nodes[itself] = ("stride", start, *step)
            for condition, holds in path if mask == width else ():
                last = self.nodes[condition]
                if last[:2] == ("cmp", "eq") and last[3] == new and self.nodes[last[4]][0] == "lit" and not holds:
                    end = self.nodes[last[4]][1]
        return (path, new), step, end, stops

    def fixed(self, register, block):
        """Whether a register keeps its value during the loop that starts at `block`."""
        definitions = self.kernel.definitions
        return register not in definitions or (
            definitions[register][0] != block and self.kernel.dominates(definitions[register][0], block)
        )


def element(kind):
    """(number of elements, size of one)"""
    match = re.match(r"<(\d+) x (\w+)>$", kind)
    return (int(match[1]), SIZES[match[2]]) if match else (1, SIZES[kind])


def address(store, pointer, known, own):
    """(buffer, nodes that sum up to an index, bytes of an element)"""
    parts = []
    definitions = store.kernel.definitions
    while pointer in definitions:
        text = definitions[pointer][1]
        if match := re.match(r"getelementptr inbounds (.*?), .* addrspace\(1\)\* (%[\w.]+), i(\d+) (\S+)$", text):
            count, size = element(match[1])
            pointer = match[2]
            parts.append((match[4], int(match[3]), count * size))
        elif match := re.match(r"bitcast .* (%[\w.]+) to", text):
            pointer = match[1]
        else:
            raise Unknown(text)
    name = store.kernel.names.get(pointer, pointer)
    if name not in OUTPUTS:
        return name, None, None
    own = min([own, *(size for _, _, size in parts)])
    nodes = []
    for index, width, size in reversed(parts):
        node = store.value(index, width, known)
        node = node if width == 64 else store.put("sext", width, 64, node)
        if size != own:
            if size % own or bin(size // own).count("1") != 1:
                raise Unknown(f"elements of {own} bytes at steps of {size}")
            node = store.put("bin", "shl", 64, node, store.put("lit", (size // own).bit_length() - 1))
        nodes.append(node)
    return name, nodes, own


def stores_of(name, text):
    """[(number, (nodes, conditions, address, count) or why it cannot be read)] for the stores to the output."""
    kernel, found = Kernel(name, text), []
    for number, (block, kind, pointer) in enumerate(kernel.stores()):
        store, known, conditions = Store(kernel), {}, []
        count, size = element(kind)
        try:
            _, nodes, own = address(store, pointer, known, size)
        except Unknown as reason:
            found.append((number, str(reason)))
            continue
        if nodes is None:
            continue
        for condition in kernel.conditions(block):
            store.add_condition(condition, known, conditions)
        conditions = store.possible(conditions)
        if conditions is not None:
            found.append((number, (tuple(store.nodes), conditions, tuple(nodes), count * size // own)))
    return found
