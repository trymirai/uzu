"""The rules of Footprint/Check.lean, in Python: what follows from a node or a condition, and what a certificate shows.

`search.py` looks for certificates with these rules and `check` runs a finished one, which also tells which nodes and
conditions it needs. Nothing here is trusted: Lean checks the certificate again.

Nodes are tuples with the fields of `Node` in Basic.lean. An inequality is a dict from a node to its coefficient, with
the constant under None, and reads `≤ 0`. A condition carries a name that stays the same when others are dropped.
"""


def linear(*terms):
    total = {}
    for factor, node in terms:
        total[node] = total.get(node, 0) + factor
    return {node: factor for node, factor in total.items() if factor}


def at_most(node, bound):
    return linear((1, node), (-bound, None))


def at_least(node, bound):
    return linear((bound, None), (-1, node))


def below(low, high, gap):
    return linear((gap, None), (1, low), (-1, high))


def same(x, node, offset):
    return [linear((-offset, None), (1, x), (-1, node)), linear((offset, None), (-1, x), (1, node))]


FALSE = {None: 1}


class Nodes:
    """The nodes of a store. Remembers which ones were looked at, and which conditions of their alternatives."""

    def __init__(self, nodes, seen=None, conditions=None):
        self.nodes = nodes
        self.seen = set() if seen is None else seen
        self.conditions = set() if conditions is None else conditions

    def __getitem__(self, node):
        self.seen.add(node)
        return self.nodes[node]

    def __len__(self):
        return len(self.nodes)

    def replace(self, node, other):
        nodes = list(self.nodes)
        nodes[node] = ("copy", other)
        return Nodes(nodes, self.seen, self.conditions)

    def literal(self, node):
        found = self[node]
        return found[1] if found[0] == "lit" else None

    def is_bin(self, node, op):
        found = self[node]
        return found[0] == "bin" and found[1] == op


def divides(nodes, divisors, node, t):
    """Whether 2^t divides a node. `divisors` lists (node, divisor)."""
    if t == 0 or any(known == node and divisor % 2**t == 0 for known, divisor in divisors):
        return True
    found = nodes[node]
    kind = found[0]
    again = lambda other, power: divides(nodes, divisors, other, power)
    if kind == "lit":
        return found[1] % 2**t == 0
    if kind == "copy":
        return again(found[1], t)
    if kind == "trunc":
        return t <= found[2] and again(found[3], t)
    if kind == "stride":
        return t <= found[3] and found[2] % 2**t == 0 and again(found[1], t)
    if kind != "bin":
        return False
    _, op, width, a, b = found
    if op == "shl":
        shift = nodes.literal(b)
        return shift is not None and shift < width and t <= width and (t <= shift or again(a, t - shift))
    if op == "and":
        return again(b, t) or again(a, t)
    if op == "or":
        return again(a, t) and again(b, t)
    if op == "add":
        return t <= width and again(a, t) and again(b, t)
    if op == "mul":
        return t <= width and (again(a, t) or again(b, t))
    return False


def origin(nodes, node, bit):
    """The node and the bit that a bit of a node comes from."""
    while True:
        found = nodes[node]
        if found[0] == "copy":
            node = found[1]
        elif found[0] == "trunc":
            node = found[3]
        elif found[0] == "bin" and found[1] == "and":
            node = found[3]
        elif found[0] == "bin" and found[1] == "lshr":
            shift = nodes.literal(found[4])
            if shift is None or shift >= found[2]:
                return node, bit
            node, bit = found[3], bit + shift
        else:
            return node, bit


def capped(nodes, bound, node, place):
    """Whether a condition on its own path keeps alternative `place` of phi `node` below the bound."""
    conditions, value = nodes.nodes[node][1][place]
    for index, (condition, holds) in enumerate(conditions):
        if holds and nodes.nodes[condition][:2] == ("cmp", "ult"):
            _, _, _, a, b = nodes.nodes[condition]
            if a == value and nodes.nodes[b][0] == "lit" and nodes.nodes[b][1] <= bound + 1:
                nodes.seen |= {condition, b}
                nodes.conditions.add((node, place, index))
                return True
    return False


def rule(nodes, divisors, i, name):
    """(what has to hold, what follows) or None."""
    found = nodes[i]
    kind, tag = found[0], name[0]
    if kind == "lit" and tag == "main":
        return [], [at_most(i, found[1]), at_least(i, found[1])]
    if kind == "copy" and tag == "main":
        return [], same(i, found[1], 0)
    if kind == "sel" and tag == "max":
        return [at_most(found[2], name[1]), at_most(found[3], name[1])], [at_most(i, name[1])]
    if kind == "phi" and tag == "max":
        open_ = [value for place, (_, value) in enumerate(found[1]) if not capped(nodes, name[1], i, place)]
        return [at_most(value, name[1]) for value in open_], [at_most(i, name[1])]
    if kind == "count":
        _, start, step, end, width, stop = found
        if tag == "main" and start < end and step > 0 and (end - start) % step == 0 and end < 2**width:
            return [], [at_most(i, end - step)]
        if tag == "until" and start == 0 and step == 1 and 0 < end < 2**width and name[1] in stop:
            return [], [below(i, name[1], 0)]
        return None
    if kind == "trunc":
        _, wide, narrow, a = found
        if tag == "main":
            return [at_most(a, 2**narrow - 1)], same(i, a, 0)
        if tag == "other":
            return [], [at_most(i, 2**narrow - 1)]
        if tag == "wrap" and narrow <= wide:
            return [at_least(a, 2**wide - 2**narrow)], same(i, a, -(2**wide - 2**narrow))
        return None
    if kind == "sext":
        _, narrow, wide, a = found
        if tag == "main":
            return [at_most(a, 2 ** (narrow - 1) - 1)], same(i, a, 0)
        if tag == "wrap":
            return [at_least(a, 2 ** (narrow - 1))], same(i, a, 2**wide - 2**narrow)
        return None
    if kind != "bin":
        return None
    _, op, width, a, b = found
    half = 2 ** (width - 1)
    if op == "add" and tag == "main":
        both = [linear((1, i), (-1, a), (-1, b)), linear((-1, i), (1, a), (1, b))]
        return [linear((-(2**width - 1), None), (1, a), (1, b))], both
    if op == "add" and tag == "wrap":
        both = [linear((2**width, None), (1, i), (-1, a), (-1, b)), linear((-(2**width), None), (-1, i), (1, a), (1, b))]
        return [linear((2**width, None), (-1, a), (-1, b))], both
    if op == "sub" and tag in ("main", "wrap"):
        wrap = 2**width if tag == "wrap" else 0
        both = [linear((-wrap, None), (1, i), (-1, a), (1, b)), linear((wrap, None), (-1, i), (1, a), (-1, b))]
        return [below(a, b, 1) if wrap else below(b, a, 0)], both
    if op == "mul":
        if tag == "main":
            factor = nodes.literal(b)
            if factor is None:
                return None
            both = [linear((1, i), (-factor, a)), linear((-1, i), (factor, a))]
            return [linear((-(2**width - 1), None), (factor, a))], both
        if tag == "max":
            return [at_most(b, 1)], [below(i, a, 0)]
        zero = {"wrap": a, "other": b}.get(tag)
        return None if zero is None else ([at_most(zero, 0)], [at_most(i, 0)])
    if op in ("shl", "lshr") and tag == "main":
        shift = nodes.literal(b)
        if shift is None or shift >= width:
            return None
        if op == "lshr":
            return [], [linear((2**shift, i), (-1, a))]
        both = [linear((1, i), (-(2**shift), a)), linear((-1, i), (2**shift, a))]
        return [linear((-(2**width - 1), None), (2**shift, a))], both
    if op == "lshr" and tag == "other":
        shift = nodes.literal(b)
        if shift is None or shift >= width:
            return None
        return [], [linear((-(2**shift - 1), None), (1, a), (-(2**shift), i))]
    if op in ("lshr", "ashr") and tag == "wrap":
        shift, inner = nodes.literal(b), nodes[a]
        if shift is None or inner[:3] != ("bin", "shl", width) or inner[4] != b or shift + 1 >= width:
            return None
        return [at_most(inner[3], 2 ** (width - 1 - shift) - 1)], same(i, inner[3], 0)
    if op == "and":
        if tag == "main":
            return [], [below(i, b, 0), below(i, a, 0)]
        bits = nodes.literal(b)
        if bits is None:
            return None
        if tag == "other" and bits & (bits + 1) == 0:
            return [at_most(a, bits)], [below(a, i, 0)]
        if tag == "mask" and bits % 2 ** name[2] == 0:
            return [at_most(a, name[1])], [at_most(i, name[1] >> name[2] << name[2])]
        return None
    if op == "or":
        if tag == "main":
            return [], [linear((1, i), (-1, a), (-1, b))]
        if tag == "join":
            high, low = (b, a) if name[2] else (a, b)
            if divides(nodes, divisors, high, name[1]):
                return [at_most(low, 2 ** name[1] - 1)], [linear((-1, i), (1, a), (1, b))]
        return None
    if op == "umin" and tag == "main":
        return [], [below(i, a, 0), below(i, b, 0)]
    if op == "smin":
        if tag == "main":
            return [at_most(a, half - 1), at_most(b, half - 1)], [below(i, a, 0), below(i, b, 0)]
        if tag == "wrap":
            return [at_most(a, half - 1), at_least(b, half)], same(i, b, 0)
        return None
    if op == "usubSat":
        if tag == "main":
            return [], [below(i, a, 0)]
        if tag == "wrap":
            return [at_least(i, 1)], [linear((1, i), (1, b), (-1, a))]
        return None
    if op in ("srem", "sdiv"):
        divisor = nodes.literal(b)
        if divisor is None or not 0 < divisor < half:
            return None
        if tag == "main":
            return [at_most(a, half - 1)], [below(i, a, 0)] + ([at_most(i, divisor - 1)] if op == "srem" else [])
        if tag == "mask" and op == "srem" and divisor % 2 ** name[2] == 0 and divides(nodes, divisors, a, name[2]):
            return [at_most(a, half - 1)], [at_most(i, divisor - 2 ** name[2])]
        return None
    if op == "udiv" and tag == "quot":
        product = nodes[name[1]]
        if product[:2] == ("bin", "mul") and product[4] == b:
            return [below(a, name[1], 1)], [below(i, product[3], 1)]
        return None
    if op in ("udiv", "urem") and tag == "band":
        if band(nodes, i) != name[1:]:
            return None
        columns, panels, x, y, first = name[1:6]
        end = below(i, columns, 1) if op == "udiv" else linear((1, None), (1, i), (1, first), (-1, panels))
        return [below(x, panels, 1), below(y, columns, 1), at_most(columns, 2**31 - 1)], [end]
    if op == "urem" and tag == "other":
        return [at_least(b, 1)], [below(i, b, 1)]
    if op == "urem" and tag == "main":
        divisor = nodes.literal(b)
        return ([], [at_most(i, divisor - 1)]) if divisor else None
    if op == "udiv" and tag == "main":
        return [at_least(b, 1)], [below(i, a, 0)]
    return None


def band(nodes, i):
    """The nodes of `rest / width` or `rest % width`, by which the tail-biting decoder visits its panels in bands of two:
    with `panels` across and `columns` down, group (x, y) has number `panels * y + x`. `first` is the first panel of its
    band, `rest` the number in the band, and `width` the panels in the band."""
    expect = lambda node, op: nodes[node][3:] if nodes[node][:3] == ("bin", op, 32) else (None, None)
    try:
        _, _, _, rest, width = nodes[i]
        number, before = expect(rest, "sub")
        two, left = expect(width, "umin")
        line, x = expect(number, "add")
        panels, y = expect(line, "mul")
        first, columns = expect(before, "mul")
        half_, one = expect(first, "shl")
        again, double = expect(half_, "udiv")
        columns_, one_ = expect(double, "shl")
        panels_, first_ = expect(left, "sub")
    except TypeError:
        return None
    if (again, columns_, one_, panels_, first_) != (number, columns, one, panels, first):
        return None
    if nodes.literal(one) != 1 or nodes.literal(two) != 2:
        return None
    return columns, panels, x, y, first, rest, width, number, before, two, left, line, half_, one, double


def norm(nodes, condition):
    """The same condition on another node: through copies, comparisons with zero, and negations."""
    node, holds = condition
    while True:
        found = nodes[node]
        if found[0] == "copy":
            node = found[1]
        elif found[0] == "cmp" and found[1] in ("eq", "ne") and nodes.literal(found[4]) == 0:
            node, holds = found[3], holds == (found[1] == "ne")
        elif found[:3] == ("bin", "xor", 1) and nodes.literal(found[4]) == 1:
            node, holds = found[3], not holds
        else:
            return node, holds


def halves(nodes, condition):
    """The two parts of a conjunction that holds, or of a disjunction that does not."""
    node, holds = condition
    found = nodes[node]
    if found[:3] == ("bin", "and" if holds else "or", 1):
        return (found[3], holds), (found[4], holds)
    return None


def half(nodes, path, condition):
    condition = norm(nodes, condition)
    for second in path:
        parts = halves(nodes, condition)
        if parts is None:
            return condition
        condition = norm(nodes, parts[second])
    return condition


def follow(nodes, node):
    while nodes[node][0] == "copy":
        node = nodes[node][1]
    return node


def order_of(nodes, condition):
    """(strict, signed, width, low, high)"""
    node, holds = condition
    found = nodes[node]
    if found[0] != "cmp" or found[1] in ("eq", "ne"):
        return None
    _, predicate, width, a, b = found
    greater, strict = predicate[1] == "g", predicate[2] == "t"
    if not holds:
        greater, strict = not greater, not strict
    return (strict, predicate[0] == "s", width) + ((b, a) if greater else (a, b))


def guard_rule(nodes, condition, name):
    tag = name[0]
    if tag in ("plain", "negative", "diff"):
        order = order_of(nodes, condition)
        if order is None:
            node, holds = condition
            return ([], [at_least(node, 1) if holds else at_most(node, 0)]) if tag == "plain" else None
        strict, signed, width, x, y = order
        half_ = 2 ** (width - 1)
        small = [at_most(x, half_ - 1), at_most(y, half_ - 1)] if signed else []
        if tag == "plain":
            return small, [below(x, y, int(strict))]
        if tag == "negative":
            return ([at_most(x, half_ - 1), at_least(y, half_)], [FALSE]) if signed else None
        found = nodes[follow(nodes, y)]
        if found[:3] == ("bin", "sub", width) and signed:
            _, _, _, a, b = found
            need = [at_most(x, half_ - 1), at_most(a, half_ - 1), at_most(b, half_ - 1)]
            return need, [linear((int(strict), None), (1, x), (1, b), (-1, a))]
        if found[:2] == ("bin", "usubSat") and strict:
            return small, [linear((1, None), (1, x), (1, found[4]), (-1, found[3]))]
        return None
    node, holds = condition
    found = nodes[node]
    if found[0] != "cmp" or found[1] not in ("eq", "ne"):
        return None
    _, predicate, _, a, b = found
    if tag == "equal":
        return ([], same(a, b, 0)) if holds == (predicate == "eq") else None
    low, high = (b, a) if name[1] else (a, b)
    return ([below(low, high, 0)], [below(low, high, 1)]) if holds != (predicate == "eq") else None


def combine(facts, parts):
    total = {}
    for factor, number in parts:
        for node, value in facts[number].items():
            total[node] = total.get(node, 0) + factor * value
    return total


def proves(facts, comb, goal):
    """`scale * goal ≤ Σ factor * fact`"""
    scale, parts = comb
    total = combine(facts, parts)
    return scale > 0 and all(total.get(node, 0) >= scale * goal.get(node, 0) for node in {*total, *goal, None})


def run(nodes, known, setup, steps):
    """The divisors and the inequalities that the steps of a leaf give. Raises AssertionError if a step is wrong."""
    hypotheses, flags, multiples_ = setup
    divisors, facts = list(multiples_), []
    for step in steps:
        tag = step[0]
        if tag == "hyp":
            facts.append(hypotheses[step[1]])
        elif tag in ("rule", "guard"):
            if tag == "rule":
                _, node, name, index, sides = step
                result = rule(nodes, divisors, node, name)
            else:
                _, key, path, name, index, sides = step
                result = guard_rule(nodes, half(nodes, path, known[key][1]), name)
            assert result and len(sides) == len(result[0]), step
            assert all(proves(facts, side, need) for side, need in zip(sides, result[0])), step
            facts.append(result[1][index])
        elif tag == "known":
            facts.append(known[step[1]][1])
        elif tag == "flag":
            _, key, path, number = step
            node, holds = half(nodes, path, known[key][1])
            flag, bit, size, tile = flags[number]
            assert holds and nodes.is_bin(node, "and"), step
            bits = nodes.literal(nodes[node][4])
            assert bits and bits & (bits - 1) == 0, step
            assert origin(nodes, nodes[node][3], bits.bit_length() - 1) == (flag, bit), step
            divisors.insert(0, (size, tile))
        elif tag == "round":
            _, number, t, constant = step
            fact = facts[number]
            assert constant % 2**t == 0 and constant - fact.get(None, 0) < 2**t, step
            assert multiples(nodes, divisors, fact, t), step
            facts.append({**{node: value for node, value in fact.items() if node is not None}, None: constant})
        elif tag == "cut":
            assert proves(facts, step[2], step[1]), step
            facts.append(step[1])
    return divisors, facts


def multiples(nodes, divisors, fact, t):
    """Whether 2^t divides every term of an inequality, without its constant."""
    for node, factor in fact.items():
        if node is not None:
            own = 0
            while own < t and factor % 2 ** (own + 1) == 0:
                own += 1
            if not divides(nodes, divisors, node, t - own):
                return False
    return True


def alternatives(nodes, node):
    found = nodes[node]
    if found[0] == "phi":
        return found[1]
    if found[0] == "sel":
        return (((found[1], True),), found[2]), (((found[1], False),), found[3])
    return None


def check(nodes, known, setup, goal, tree, used):
    """Runs a certificate like `checkTree`. `known` maps a name to ("guard", condition) or ("fact", inequality).
    Collects in `used` the names it needs."""
    tag = tree[0]
    if tag in ("leaf", "absurd"):
        used |= {step[1] for step in tree[1] if step[0] in ("guard", "known", "flag")}
        divisors, facts = run(nodes, known, setup, tree[1])
        if tag == "absurd":
            assert proves(facts, tree[2], FALSE)
            return
        assert len(tree[2]) == len(goal[0]) and all(proves(facts, c, g) for c, g in zip(tree[2], goal[0]))
        assert all(divides(nodes, divisors, node, t) for node, t in goal[1])
    elif tag == "split":
        _, node, trees = tree
        found = alternatives(nodes, node)
        assert len(found) == len(trees)
        for place, ((conditions, value), child) in enumerate(zip(found, trees)):
            more = {("split", node, place, n): ("guard", condition) for n, condition in enumerate(conditions)}
            check(nodes.replace(node, value), known | more, setup, goal, child, used)
    elif tag == "sign":
        _, node, low, high = tree
        assert nodes.is_bin(node, "sub")
        _, _, _, a, b = nodes[node]
        check(nodes, known | {("sign", node, 0): ("fact", below(b, a, 0))}, setup, goal, low, used)
        check(nodes, known | {("sign", node, 1): ("fact", below(a, b, 1))}, setup, goal, high, used)
    elif tag == "either":
        _, key, *trees = tree
        used.add(key)
        for place, (part, child) in enumerate(zip(options(nodes, known[key][1]), trees)):
            check(nodes, known | {("either", key, place): ("guard", part)}, setup, goal, child, used)


def options(nodes, condition):
    """The two parts of a disjunction that holds, or of a conjunction that does not."""
    node, holds = norm(nodes, condition)
    found = nodes[node]
    if found[:3] == ("bin", "or" if holds else "and", 1):
        return (found[3], holds), (found[4], holds)
    return None


class Parts:
    """An address as `rows * stride + columns`. A row part is a node or a fixed number."""

    def __init__(self, rows=(), fixed=0, columns=(), joins=()):
        self.rows, self.fixed, self.columns, self.joins = tuple(rows), fixed, tuple(columns), tuple(joins)

    def __add__(self, other):
        return Parts(
            self.rows + other.rows,
            self.fixed + other.fixed,
            self.columns + other.columns,
            self.joins + other.joins,
        )

    def row_goal(self):
        return linear((1 + self.fixed, None), *((1, node) for node in self.rows), (-1, 0))

    def column_goal(self, count):
        return linear((count, None), *((1, node) for node in self.columns), (-1, 1))

    def join_goal(self):
        return [at_most(low, 2**t - 1) for _, low, t in self.joins], [(high, t) for high, _, t in self.joins]


STRIDE = 2


def parts_of(nodes, joins, node):
    """`joins` maps an `or` to (t, swap)."""
    found = nodes[node]
    if found[0] == "copy":
        return parts_of(nodes, joins, found[1])
    if found[0] == "sext" and 32 <= found[1] <= found[2]:
        return parts_of(nodes, joins, found[3])
    if found[0] == "bin" and found[2] >= 32:
        _, op, width, a, b = found
        if op == "add":
            return parts_of(nodes, joins, a) + parts_of(nodes, joins, b)
        if op == "mul" and STRIDE in (a, b):
            return Parts(rows=[b if a == STRIDE else a])
        if op == "shl" and a == STRIDE and nodes.literal(b) is not None and nodes.literal(b) < width:
            return Parts(fixed=2 ** nodes.literal(b))
        if op == "or" and node in joins:
            t, swap = joins[node]
            high, low = (b, a) if swap else (a, b)
            return parts_of(nodes, joins, a) + parts_of(nodes, joins, b) + Parts(joins=[(high, low, t)])
    return Parts(columns=[node])


def address_parts(nodes, joins, address):
    return sum((parts_of(nodes, joins, node) for node in address), Parts())
