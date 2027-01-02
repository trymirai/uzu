#!/usr/bin/env python3
"""Proves where compiled kernels write: one certificate for every store to the output of a projection.

    footprint.py METAL_DIR    write the certificates to Footprint/Certificates/, for `lake build Certificates`

METAL_DIR is `out/metal` of a release build of uzu-engine. `reader.py` takes the stores out of the compiled kernels,
`search.py` looks for a certificate for each of them, and Lean checks the certificates. The certificates are about the
kernels of this checkout and of this Metal compiler, so they are not committed. Fails if a store has no certificate.
"""
import collections
import concurrent.futures
import pathlib
import re
import sys

import reader
import search
from rules import Nodes, address_parts, at_least, at_most, check, linear

MOST = 2**20


# How the rows of the weights of a vector product can lie: in order, in tiles of 32, in groups of 32, or picked by a list.
LAYOUTS = ("plain", "tiled", "interleaved", "gathered")


def families(name):
    """The families of a kernel with their numbers, as in Footprint/Families.lean. Each one is a way in which the engine
    uses the kernel."""
    kind = kind_of(name)
    if kind in ("Gemm", "GemmTrellis"):
        rows, columns, _ = map(int, re.search(r"Tile(\d+)x(\d+)x(\d+)", name).groups())
        groups = re.search(r"Simdgroups(\d+)x(\d+)(?:x(\d+))?(.*)", name)
        down, across, deep = int(groups[1]), int(groups[2]), int(groups[3] or 1)
        flags = [flag == "true" for flag in re.findall(r"S\dV(true|false)", groups[4])]
        matrix_unit, int8 = (flags[1], "Int8" in name) if kind == "Gemm" else (flags[0], flags[2])
        small = matrix_unit and int8 and deep == 1
        aligned = (rows // down, columns // across) if small else (rows, columns)
        # Only kernels with full-precision weights may visit the tiles in Morton order, which leaves the grid.
        in_grid = kind == "GemmTrellis" or not re.search(
            r"Simdgroups[\dx]+(S\dV(true|false))+S13VFullPrecision", name
        )
        return [("gemm", rows, columns, *aligned, down * across * deep, int(in_grid))]
    if kind == "Gemv":
        numbers = re.search(r"S\dV(?:true|false)S1V(\d)S[12]V(\d+)S[12]V\d+S1V\dS1V(\d)$", name)
        return [("gemv", *map(int, numbers.groups()), full, layout) for full in (1, 0) for layout in LAYOUTS]
    if kind == "GemvMxuTiled":
        return [("gemvTiled",)]
    if kind == "GemmTrellisDecode":
        return [("decode", full, one) for full in (0, 1) for one in (0, 1)]
    if kind == "GemmTailBitingDecode":
        return [("tailBiting", int(re.search(r"V(\d+)$", name)[1]), full) for full in (0, 1)]
    if kind == "GemmTrellisReduce":
        return [("trellisReduce",)]
    if kind == "ActivationTransform":
        return [("rotation",)]
    return []


def setup(family):
    """What the engine promises: inequalities, flags (node, bit, size, tile) that promise a multiple of the tile, and
    multiples (node, number) that hold without a flag."""
    at = reader.NUMBER
    is_ = lambda node, number: [at_most(at[node], number), at_least(at[node], number)]
    inside = lambda tile, group, more, size: linear((more, None), (tile, at[group]), (-1, at[size]))
    facts = [
        at_least(at["rows"], 1),
        at_least(at["columns"], 1),
        at_most(at["rows"], MOST),
        at_most(at["columns"], MOST),
        at_most(at["lane"], 31),
    ]
    rotated = (at["output_transform"], 2, at["columns"], 32)
    kind, *numbers = family
    if kind not in ("trellisReduce", "rotation"):
        facts += [at_most(at["thread_x"], 31)]
    if kind == "gemm":
        rows, columns, aligned_rows, aligned_columns, simdgroups, in_grid = numbers
        facts += [
            at_most(at["group_z"], 0),
            at_most(at["partition_count"], 1),
            at_most(at["simd_group"], simdgroups - 1),
            at_least(at["groups_per_row"], 1),
            at_least(at["groups_per_column"], 1),
            inside(columns, "groups_per_row", 1 - columns, "columns"),
            inside(rows, "groups_per_column", 1 - rows, "rows"),
        ]
        if in_grid:
            facts += [inside(columns, "group_x", 1, "columns"), inside(rows, "group_y", 1, "rows")]
        alignment = at["alignment"]
        flags = [(alignment, 0, at["rows"], aligned_rows), (alignment, 1, at["columns"], aligned_columns), rotated]
        return facts, flags, []
    if kind == "gemv":
        rows, columns, simdgroups, full, layout = numbers
        facts += [at_most(at["thread_y"], simdgroups - 1), *is_("full_tile", full)]
        if layout == "gathered":
            facts += is_("gathered", 1)
        else:
            facts += [*is_("gathered", 0), *is_("layout", ("plain", "tiled", "interleaved").index(layout))]
        if full:
            facts += [inside(rows, "group_x", rows, "rows"), inside(columns, "group_y", columns, "columns")]
            return facts, [rotated], [(at["columns"], 32)] if layout == "tiled" else []
        facts += [inside(rows, "group_x", 1, "rows")]
        if layout != "tiled":
            return [*facts, inside(columns, "group_y", 1, "columns")], [rotated], []
        # The kernel visits all rows of the last group of 32.
        facts += [inside(columns, "group_y", 1, "padded"), linear((-31, None), (1, at["padded"]), (-1, at["columns"]))]
        return facts, [rotated], [(at["padded"], 32)]
    if kind == "gemvTiled":
        return [*facts, inside(32, "group_x", 32, "columns")], [], []
    if kind == "decode":
        full, one = numbers
        facts += [at_most(at["thread_y"], 3), *is_("full_tile", full), inside(16, "group_y", 16 if full else 1, "columns")]
        if one:
            facts += [*is_("panel_size", 1), inside(1, "group_x", 1, "rows")]
        else:
            facts += [*is_("group_x", 0), inside(1, "panel_size", 0, "rows")]
        return facts, [], []
    if kind == "tailBiting":
        tokens, full = numbers
        facts += [*is_("full_tile", full), inside(tokens, "group_x", 1, "rows"), inside(16, "group_y", 1, "columns")]
        return facts, [], [(at["rows"], tokens), (at["columns"], 16)] if full else []
    if kind == "trellisReduce":
        return [*facts, at_most(at["thread_x"], 255), at_least(at["columns"], 4)], [], [(at["columns"], 4)]
    if kind == "rotation":
        facts += [at_most(at["thread_x"], 127), at_most(at["operation"], 1), *is_("in_place", 1)]
        facts += [inside(512, "group_x", 1, "columns"), inside(1, "group_y", 1, "rows")]
        return facts, [], [(at["columns"], 4)]
    raise ValueError(family)


def operands(node):
    kind = node[0]
    if kind == "phi":
        return [other for conditions, value in node[1] for other in [condition for condition, _ in conditions] + [value]]
    if kind == "sel":
        return list(node[1:])
    if kind == "count":
        return list(node[5])
    if kind in ("copy", "stride"):
        return [node[1]]
    if kind in ("trunc", "sext"):
        return [node[3]]
    return list(node[3:]) if kind in ("bin", "cmp") else []


def rename(node, move):
    """The same node with other numbers for its operands."""
    kind = node[0]
    if kind == "phi":
        paths = ((tuple((move[condition], holds) for condition, holds in path), move[value]) for path, value in node[1])
        return ("phi", tuple(paths))
    if kind == "sel":
        return ("sel", *(move[other] for other in node[1:]))
    if kind == "count":
        return (*node[:5], tuple(move[other] for other in node[5]))
    if kind in ("copy", "stride"):
        return (kind, move[node[1]], *node[2:])
    if kind in ("trunc", "sext"):
        return (*node[:3], move[node[3]])
    return (*node[:3], *(move[other] for other in node[3:])) if kind in ("bin", "cmp") else node


# These rules name nodes, the others only numbers.
NAMES_NODES = ("until", "quot", "band")


class Compact:
    """A store with only what its certificate needs: the other conditions are gone and the other nodes are `any`."""

    def __init__(self, nodes, guards, address, count, setup_, joins, trees):
        self.nodes, self.used = Nodes(list(nodes)), set()
        known = {("site", number): ("guard", guard) for number, guard in enumerate(guards)}
        parts = address_parts(self.nodes, joins, address)
        goals = {"row": ([parts.row_goal()], []), "column": ([parts.column_goal(count)], []), "join": parts.join_goal()}
        self.mentioned = set(address)
        for what, tree in trees.items():
            check(self.nodes, known, setup_, goals[what], tree, self.used)
            self.collect(tree)
        chosen = [number for number in range(len(guards)) if ("site", number) in self.used]
        self.mentioned |= {*range(len(reader.SYMBOLS)), *(guards[number][0] for number in chosen)}
        needed, left = {}, list(self.mentioned)
        while left:
            node = left.pop()
            if node not in needed:
                needed[node] = self.general(node)
                left += operands(needed[node])
        self.move = {node: place for place, node in enumerate(sorted(needed))}
        known = {("site", number): place for place, number in enumerate(chosen)}
        self.site = (
            tuple(rename(needed[node], self.move) for node in sorted(needed)),
            tuple((self.move[guards[number][0]], guards[number][1]) for number in chosen),
            tuple(self.move[node] for node in address),
            count,
        )
        empty = ("absurd", [], (0, []))
        self.certificate = (
            tuple((self.move[node], t, swap) for node, (t, swap) in sorted(joins.items()) if node in self.move),
            *(self.tree(trees[what], known) if what in trees else empty for what in ("row", "column", "join")),
        )

    def paths(self, node, place):
        """Which conditions of an alternative are needed."""
        conditions, _ = self.nodes.nodes[node][1][place]
        return [
            n
            for n in range(len(conditions))
            if (node, place, n) in self.nodes.conditions or ("split", node, place, n) in self.used
        ]

    def general(self, node):
        found = self.nodes.nodes[node]
        if node not in self.nodes.seen:
            return ("any",)
        if found[0] != "phi":
            return found
        choices = enumerate(found[1])
        return ("phi", tuple((tuple(path[n] for n in self.paths(node, i)), value) for i, (path, value) in choices))

    def collect(self, tree):
        """The nodes that a certificate names."""
        if tree[0] in ("leaf", "absurd"):
            for step in tree[1]:
                if step[0] == "rule":
                    self.mentioned |= {step[1]} | (set(step[2][1:]) if step[2][0] in NAMES_NODES else set())
                elif step[0] == "cut":
                    self.mentioned |= set(step[1]) - {None}
        else:
            if tree[0] in ("split", "sign"):
                self.mentioned.add(tree[1])
            for child in tree[2] if tree[0] == "split" else tree[2:]:
                self.collect(child)

    def tree(self, tree, known):
        """The certificate with new numbers. `known` gives the place of each condition in the list that Lean keeps."""
        kind = tree[0]
        if kind in ("leaf", "absurd"):
            return (kind, [self.step(step, known) for step in tree[1]], tree[2])
        if kind == "split":
            _, node, children = tree
            result = []
            for place, child in enumerate(children):
                is_phi = self.nodes.nodes[node][0] == "phi"
                more = [("split", node, place, n) for n in (self.paths(node, place) if is_phi else (0,))]
                result.append(self.tree(child, known | {key: len(known) + n for n, key in enumerate(more)}))
            return ("split", self.move[node], result)
        _, place, *children = tree
        children = [self.tree(child, known | {(kind, place, n): len(known)}) for n, child in enumerate(children)]
        return (kind, self.move[place] if kind == "sign" else known[place], *children)

    def step(self, step, known):
        kind = step[0]
        if kind == "rule":
            _, node, name, index, sides = step
            name = (name[0], *(self.move[other] for other in name[1:])) if name[0] in NAMES_NODES else name
            return (kind, self.move[node], name, index, sides)
        if kind in ("guard", "known", "flag"):
            return (kind, known[step[1]], *step[2:])
        if kind == "cut":
            fact = {node if node is None else self.move[node]: factor for node, factor in step[1].items()}
            return (kind, fact, step[2])
        return step


def certify(job):
    """The compact store with its certificate, or None."""
    (nodes, guards, address, count), kind = job
    setup_ = setup(kind)
    guards = relevant(nodes, guards, address)
    found = search.certificate(nodes, guards, address, count, setup_)
    if found is None:
        return None
    result = Compact(nodes, guards, address, count, setup_, *found)
    return result.site, result.certificate


SHAPE = ("rows", "columns", "alignment", "partition_count", "output_transform", "full_tile", "layout", "gathered")
SHAPE += ("panel_size", "operation", "in_place")


def relevant(nodes, guards, address):
    """Only conditions that share a quantity with the address, or speak of the shape of the output."""
    inside = lambda node: set(search.below_nodes(Nodes(nodes), [node]))
    about = set().union(*map(inside, address)) | {reader.NUMBER[name] for name in SHAPE}
    about = {node for node in about if nodes[node][0] != "lit"}
    return [guard for guard in guards if inside(guard[0]) & about]


# Kernels that `reader.py` finds as well, and why they have no certificate here.
ELSEWHERE = {
    "GemmSplitKReduce": "proved as a whole in SplitKReduce.lean",
    "OpenTrellisTransform": "writes packed activations, not the output of a projection",
}


def kind_of(name):
    return re.match(r"_D\d+([A-Za-z]+?)(S\d|$)", name)[1]


def read_kernel(job):
    name, module = job
    return name, reader.stores_of(name, reader.flatten(name, module))


def modules_of(metal):
    """[(name, compiled kernel as text)]"""
    libraries = [library for folder in reader.FOLDERS for library in sorted((metal / folder).glob("*.metallib"))]
    with concurrent.futures.ThreadPoolExecutor() as pool:
        return [pair for found in pool.map(reader.disassemble, libraries) for pair in found]


class Words:
    """Stores and certificates as the words that Footprint/Load.lean reads."""

    def many(self, item, values):
        return [str(len(values)), *(word for value in values for word in item(value))]

    def plain(self, values):
        """Names and numbers, and pairs of them."""
        flat = (word for value in values for word in (value if isinstance(value, tuple) else (value,)))
        return [str(int(word)) if isinstance(word, bool) else str(word) for word in flat]

    def node(self, node):
        if node[0] == "phi":
            return ["phi", *self.many(lambda way: [*self.many(self.plain, way[0]), str(way[1])], node[1])]
        if node[0] == "count":
            return [*self.plain(node[:5]), *self.numbers(node[5])]
        return self.plain(node[1:] if node[0] in ("bin", "cmp") else node)

    def numbers(self, values):
        return self.many(lambda value: self.plain([value]), values)

    def site(self, site):
        nodes, guards, address, count = site
        return [*self.many(self.node, nodes), *self.many(self.plain, guards), *self.numbers(address), str(count)]

    def comb(self, comb):
        return [str(comb[0]), *self.many(self.plain, comb[1])]

    def step(self, step):
        kind = step[0]
        if kind in ("hyp", "known", "round"):
            return [{"hyp": "h", "known": "k", "round": "u"}[kind], *self.plain(step[1:])]
        if kind == "rule":
            _, node, name, index, sides = step
            return ["r", str(node), *self.plain(name), str(index), *self.many(self.comb, sides)]
        if kind == "guard":
            _, place, path, name, index, sides = step
            return ["g", str(place), *self.numbers(path), *self.plain(name), str(index), *self.many(self.comb, sides)]
        if kind == "flag":
            return ["f", str(step[1]), *self.numbers(step[2]), str(step[3])]
        fact = step[1]
        terms = [(factor, node) for node, factor in fact.items() if node is not None]
        return ["c", str(fact.get(None, 0)), *self.many(self.plain, terms), *self.comb(step[2])]

    def tree(self, tree):
        kind, *rest = tree
        if kind == "leaf":
            return [kind, *self.many(self.step, rest[0]), *self.many(self.comb, rest[1])]
        if kind == "absurd":
            return [kind, *self.many(self.step, rest[0]), *self.comb(rest[1])]
        if kind == "split":
            return [kind, str(rest[0]), *self.many(self.tree, rest[1])]
        return [kind, str(rest[0]), *self.tree(rest[1]), *self.tree(rest[2])]

    def entry(self, entry):
        family, site, (joins, *trees) = entry
        ends = [word for tree in trees for word in self.tree(tree)]
        return [*self.plain(family), *self.site(site), *self.many(self.plain, joins), *ends]


PARTS = 20
PART = """import UzuAir.Footprint.Load
/-! Written by footprint.py. -/
namespace UzuAir.Footprint.Certificates
set_option maxRecDepth 100000

entries part{number} "{length}
{entries}"

end UzuAir.Footprint.Certificates
"""
ALL = """{imports}
/-! Written by footprint.py: {stores} stores of {kernels} compiled kernels, {entries} different ones. -/
namespace UzuAir.Footprint.Certificates

noncomputable def parts : List (List Entry) := [{names}]

theorem checked : ∀ l ∈ parts, checkAll l = true := by
  simp only [parts, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
  exact ⟨{proofs}⟩

/-- **Every store to the output of a projection stays inside its own columns.** See `Footprint.inside`. -/
theorem inside {{l : List Entry}} (hl : l ∈ parts) {{e : Entry}} (he : e ∈ l) {{v : Nat → Nat}}
    (nodes : NodesHold v e.site.nodes) (guards : ∀ g ∈ e.site.guards, Truth v g) (promise : e.family.Promise v)
    (hn : v At.columns ≤ v At.stride) (hb : v At.rows * v At.stride ≤ 2 ^ 31) : e.site.Inside v :=
  Footprint.inside (checked l hl) he nodes guards promise hn hb

end UzuAir.Footprint.Certificates

open Lean Elab Command in
run_cmd do
  for axiom_ in ← liftCoreM (collectAxioms ``UzuAir.Footprint.Certificates.inside) do
    unless [``propext, ``Classical.choice, ``Quot.sound].contains axiom_ do throwError "non-standard axiom: {{axiom_}}"
"""


def write(entries, stores, kernels):
    folder = pathlib.Path(__file__).resolve().parent / "Certificates"
    folder.mkdir(exist_ok=True)
    words = sorted((" ".join(Words().entry(entry)) for entry in entries), key=lambda text: (len(text), text))
    numbers = [f"{number:02}" for number in range(PARTS)]
    for place, number in enumerate(numbers):
        part = words[place::PARTS]
        text = PART.format(number=number, length=len(part), entries="\n".join(part))
        (folder / f"Part{number}.lean").write_text(text)
    text = ALL.format(
        imports="\n".join(["import UzuAir.Footprint.Promises"] + [
            f"import UzuAir.Footprint.Certificates.Part{number}" for number in numbers
        ]),
        stores=stores,
        kernels=kernels,
        entries=len(words),
        names=", ".join(f"part{number}" for number in numbers),
        proofs=", ".join(f"part{number}.checked" for number in numbers),
    )
    (folder / "All.lean").write_text(text)


def main():
    metal = pathlib.Path(sys.argv[1])
    jobs, skipped, problems, total = collections.defaultdict(list), set(), [], 0
    with concurrent.futures.ProcessPoolExecutor() as pool:
        modules = modules_of(metal)
        proved = [pair for pair in modules if kind_of(pair[0]) not in ELSEWHERE]
        skipped = {kind_of(name) for name, _ in modules} & set(ELSEWHERE)
        for name, stores in pool.map(read_kernel, proved):
            ways = families(name)
            if not stores or not ways:
                problems.append(f"{name}: no store to the output found" if ways else f"{name}: unknown kind of kernel")
            for number, store in stores:
                total += 1
                if isinstance(store, str):
                    problems.append(f"{name}, store {number}: {store}")
                    continue
                for way in ways:
                    jobs[store, way].append(f"{name}, store {number}, {' '.join(map(str, way))}")
        entries = {}
        for (job, places), found in zip(jobs.items(), pool.map(certify, jobs, chunksize=4)):
            if found is None:
                problems += [f"{place}: no certificate" for place in places]
            else:
                site, certificate = found
                entries[job[1], site] = (job[1], site, certificate)
    for kind in sorted(skipped):
        print(f"{kind}: {ELSEWHERE[kind]}")
    if problems:
        sys.exit("\n".join([*problems[:20], f"{len(problems)} problems"]))
    write(entries.values(), total, len(proved))
    print(f"{total} stores of {len(proved)} kernels, {len(entries)} different certificates")


if __name__ == "__main__":
    main()
