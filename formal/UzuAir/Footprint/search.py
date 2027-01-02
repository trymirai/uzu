"""Looks for a certificate that a store stays inside its columns. Nothing here is trusted: Lean checks the result."""
import math
from fractions import Fraction

from rules import *

HUGE = 2**64
# The symbols that matter to a goal, and the ones that only matter to the other goal. Numbers as in reader.SYMBOLS.
GOALS = {"row": ({0, 11}, {1, 3, 10}), "column": ({1, 10}, {0, 4, 11}), "join": (set(), set())}
FLAGS = {13, 14, 15, 16}


def eliminate(row, line, column):
    """`row` times a positive number, plus a multiple of `line`, so that `column` is gone. `line[column]` is positive."""
    factor, pivot = row[column], line[column]
    shared = math.gcd(factor, pivot)
    factor, pivot = factor // shared, pivot // shared
    if pivot != 1:
        for other in row:
            row[other] *= pivot
    for other, value in line.items():
        new = row.get(other, 0) - factor * value
        if new:
            row[other] = new
        else:
            row.pop(other, None)
    if pivot != 1:
        shared = math.gcd(*row.values())
        if shared > 1:
            for other in row:
                row[other] //= shared


RIGHT = "right side"


class Facts:
    """A growing list of inequalities, and `prove`, which finds a combination of them by the exact dual simplex."""

    def __init__(self):
        self.list, self.positive, self.points = [], {}, []

    def add(self, fact):
        for node, factor in fact.items():
            if factor > 0:
                self.positive.setdefault(node, []).append(len(self.list))
        self.list.append(fact)
        self.points = [point for point in self.points if value_at(fact, point) <= 0]

    def prove(self, goal):
        """(scale, [(factor, number of a fact)]) with `scale * goal ≤ Σ factor * fact`, or None."""
        if any(value_at(goal, point) > 0 for point in self.points):
            return None
        numbers, left, seen = set(), [*goal, None], set()
        while left:
            node = left.pop()
            if node not in seen:
                seen.add(node)
                for number in self.positive.get(node, ()):
                    if number not in numbers:
                        numbers.add(number)
                        left += [other for other, factor in self.list[number].items() if factor < 0]
        numbers = sorted(numbers)
        atoms = list(dict.fromkeys([None, *goal, *(node for number in numbers for node in self.list[number])]))
        # Row: surplus - Σ factor * fact[atom] = -goal[atom]. Columns are facts, and ~row for a surplus.
        place = {atom: row for row, atom in enumerate(atoms)}
        table = [{~row: 1} for row in range(len(atoms))]
        for column, number in enumerate(numbers):
            for node, factor in self.list[number].items():
                if factor:
                    table[place[node]][column] = -factor
        for atom, factor in goal.items():
            if factor:
                table[place[atom]][RIGHT] = -factor
        basis = [~row for row in range(len(atoms))]
        cost = {column: 1 for column in range(len(numbers))}
        for _ in range(300):
            bad = [i for i, row in enumerate(table) if row.get(RIGHT, 0) < 0]
            if not bad:
                values = {
                    column: Fraction(table[i][RIGHT], table[i][column])
                    for i, column in enumerate(basis)
                    if column >= 0 and RIGHT in table[i]
                }
                scale = math.lcm(1, *(value.denominator for value in values.values()))
                return scale, [(int(value * scale), numbers[column]) for column, value in sorted(values.items())]
            row = min(bad, key=lambda i: (table[i][RIGHT] / table[i][basis[i]], i))
            line = table[row]
            negative = [column for column, value in line.items() if value < 0 and column != RIGHT]
            if not negative:
                # This row is a point where all facts hold and the goal does not.
                self.points.append({atom: line[~i] for i, atom in enumerate(atoms) if ~i in line})
                return None
            column = min(negative, key=lambda j: (cost.get(j, 0) / -line[j], j))
            line = table[row] = {other: -value for other, value in line.items()}
            for i, other in enumerate(table):
                if i != row and column in other:
                    eliminate(other, line, column)
            if column in cost:
                eliminate(cost, line, column)
            basis[row] = column
        return None


def value_at(fact, point):
    return sum(factor * point[node] for node, factor in fact.items() if node in point)


def below_nodes(nodes, roots, paths=True):
    """The nodes that the roots are computed from, in order, with or without the conditions of alternatives."""
    seen, left = set(), list(roots)
    while left:
        node = left.pop()
        if node in seen:
            continue
        seen.add(node)
        found = nodes.nodes[node]
        if found[0] == "phi":
            for conditions, value in found[1]:
                left += [condition for condition, _ in conditions if paths] + [value]
        elif found[0] == "sel":
            left += found[1:]
        elif found[0] == "count":
            left += found[5]
        elif found[0] in ("copy", "stride"):
            left.append(found[1])
        elif found[0] in ("trunc", "sext"):
            left.append(found[3])
        elif found[0] in ("bin", "cmp"):
            left += found[3:]
    return sorted(seen)


class Leaf:
    """Collects what follows from the nodes and the conditions, one step per inequality."""

    def __init__(self, nodes, known, setup, needed):
        self.nodes, self.known, self.setup = nodes, known, setup
        self.facts, self.steps, self.divisors, self.bounds, self.undecided = Facts(), [], list(setup[2]), {}, []
        for number, fact in enumerate(setup[0]):
            self.add(fact, ("hyp", number))
        for node in needed:
            if nodes[node][0] == "lit":
                self.node(node)
        divisions = [nodes.nodes[node] for node in needed if nodes.nodes[node][:2] in (("bin", "udiv"), ("bin", "urem"))]
        self.divides = any(nodes.nodes[found[4]][0] != "lit" for found in divisions)
        self.conditions = []
        for key, (kind, value) in known.items():
            if kind == "fact":
                self.add(value, ("known", key))
            else:
                self.conjuncts(key, (), value)
        self.flags()
        later = [entry for entry in self.conditions if not self.condition(*entry, early=True)]
        for node in needed:
            if nodes[node][0] != "lit":
                self.node(node)
        for entry in later:
            self.condition(*entry, early=False)
        for node in needed:
            if nodes.is_bin(node, "usubSat"):
                self.apply("rule", (node, ("wrap",)))
        self.strict_differences(needed)
        self.round()

    def add(self, fact, step):
        self.facts.add(fact)
        self.steps.append(step)

    def prove(self, goal):
        return self.facts.prove(goal)

    def conjuncts(self, key, path, condition):
        condition = norm(self.nodes, condition)
        parts = halves(self.nodes, condition)
        if parts is None:
            self.conditions.append((key, path, condition))
        else:
            self.conjuncts(key, (*path, False), parts[0])
            self.conjuncts(key, (*path, True), parts[1])

    def flags(self):
        for key, path, (node, holds) in self.conditions:
            if not holds or not self.nodes.is_bin(node, "and"):
                continue
            bits = self.nodes.literal(self.nodes[node][4])
            if not bits or bits & (bits - 1):
                continue
            place = origin(self.nodes, self.nodes[node][3], bits.bit_length() - 1)
            for number, (flag, bit, size, tile) in enumerate(self.setup[1]):
                if (flag, bit) == place and (size, tile) not in self.divisors:
                    self.divisors.insert(0, (size, tile))
                    self.steps.append(("flag", key, path, number))

    def apply(self, kind, place):
        """Adds all that a rule gives, if what it asks for can be shown."""
        if kind == "rule":
            result = rule(self.nodes, self.divisors, *place)
        else:
            result = guard_rule(self.nodes, *place[2:])
            place = (*place[:2], place[3])
        if result is None:
            return False
        sides = []
        for need in result[0]:
            found = self.prove(need)
            if found is None:
                return False
            sides.append(found)
        for index, fact in enumerate(result[1]):
            if fact not in self.facts.list:
                self.add(fact, (kind, *place, index, sides))
        return True

    def condition(self, key, path, condition, early):
        """Conditions between unsigned numbers say something at once. The others need bounds first."""
        use = lambda *name: self.apply("guard", (key, path, condition, name))
        order = order_of(self.nodes, condition)
        if order is None and self.nodes[condition[0]][0] == "cmp":
            if early:
                return use("equal")
            return use("differ", False) or use("differ", True)
        if early and order and order[1]:
            return False
        use("plain") or use("negative")
        use("diff")
        return True

    def bound(self, node):
        """An upper bound of a node, for the rules that name one. It is a guess: the rule has to prove it."""
        if node in self.bounds:
            return self.bounds[node]
        best = HUGE
        literals = self.nodes.nodes
        for fact in self.facts.list:
            if fact.get(node, 0) > 0 and all(o in (node, None) or literals[o][0] == "lit" for o in fact):
                rest = sum(factor * literals[o][1] for o, factor in fact.items() if o not in (node, None))
                best = min(best, -(fact.get(None, 0) + rest) // fact[node])
        self.bounds[node] = best
        found = self.nodes.nodes[node]
        kind = found[0]
        if kind == "lit":
            best = found[1]
        elif kind == "copy":
            best = min(best, self.bound(found[1]))
        elif kind in ("trunc", "sext"):
            best = min(best, self.bound(found[3]))
        elif kind == "sel":
            best = min(best, max(self.bound(found[2]), self.bound(found[3])))
        elif kind == "phi" and found[1]:
            best = min(best, max(min(self.bound(value), self.cap(cs, value)) for cs, value in found[1]))
        elif kind == "bin":
            _, op, _, a, b = found
            other = self.nodes.nodes[b]
            literal = other[1] if other[0] == "lit" else None
            if op in ("and", "umin", "smin"):
                best = min(best, self.bound(a), self.bound(b))
            elif op in ("add", "or"):
                best = min(best, self.bound(a) + self.bound(b))
            elif op == "mul":
                best = min(best, self.bound(a) * self.bound(b))
            elif op == "shl" and literal is not None:
                best = min(best, self.bound(a) << literal)
            elif op == "lshr" and literal is not None:
                best = min(best, self.bound(a) >> literal)
            elif op == "srem" and literal:
                best = min(best, literal - 1, self.bound(a))
        self.bounds[node] = best
        return best

    def cap(self, conditions, value):
        bounds = [HUGE]
        for condition, holds in conditions:
            found = self.nodes.nodes[condition]
            if holds and found[:2] == ("cmp", "ult") and found[3] == value and self.nodes.nodes[found[4]][0] == "lit":
                bounds.append(self.nodes.nodes[found[4]][1] - 1)
        return min(bounds)

    def node(self, i):
        use = lambda *name: self.apply("rule", (i, name))
        found = self.nodes[i]
        kind = found[0]
        if kind in ("lit", "copy"):
            use("main")
        elif kind in ("sel", "phi"):
            if self.bound(i) < 2**31:
                use("max", self.bound(i))
        elif kind == "count":
            use("main")
            for stop in found[5]:
                use("until", stop)
        elif kind == "trunc":
            use("main") or use("wrap") or use("other")
        elif kind == "sext":
            use("main") or use("wrap")
        elif kind == "bin":
            self.operation(i, use, *found[1:])

    def operation(self, i, use, op, width, a, b):
        if op == "sub":
            if not use("main") and not use("wrap"):
                self.undecided.append(i)
        elif op == "mul":
            use("main") or use("wrap") or use("other") or use("max", 1)
        elif op in ("lshr", "ashr"):
            shift = self.nodes.literal(b)
            if not use("wrap") and use("main") and shift:
                self.round_down(i, 2**shift, a, shift)
            if op == "lshr" and self.divides:
                use("other")
        elif op == "and":
            use("main")
            literal = self.nodes.literal(b)
            if literal and literal + (literal & -literal) == 2**width:
                self.round_down(i, 1, a, (literal & -literal).bit_length() - 1)
            if not use("other") and literal and literal % 2 == 0:
                t = (literal & -literal).bit_length() - 1
                if self.bound(a) < 2**width and self.bound(a) % 2**t:
                    use("mask", self.bound(a), t)
        elif op == "or":
            use("main")
            for low, swap in ((b, False), (a, True)):
                t = self.bound(low).bit_length()
                if 0 < t <= width and use("join", t, swap):
                    break
        elif op in ("add", "smin"):
            use("main") or use("wrap")
        elif op == "srem":
            if use("main"):
                use("mask", 0, 2) or use("mask", 0, 1)
        elif op in ("udiv", "urem") and self.nodes.literal(b) is None:
            found = band(self.nodes, i)
            if found:
                columns, panels, x, y = found[:4]
                self.sharpen((1, x), (-1, panels))
                self.sharpen((1, y), (-1, columns))
                if use("band", *found):
                    return
            if op == "urem":
                self.sharpen((-1, b))
                use("other")
            else:
                products = [other for other, product in enumerate(self.nodes.nodes) if product[:2] == ("bin", "mul")]
                any(use("quot", other) for other in products if self.nodes.nodes[other][4] == b) or use("main")
        else:
            use("main")

    def sharpen(self, *terms):
        """`terms + 1 ≤ 0`, if it is known for some multiple of the terms."""
        if self.prove(linear((1, None), *terms)) is None:
            for t in range(1, 8):
                fact = linear((1, None), *((2**t * factor, node) for factor, node in terms))
                comb = self.prove(fact)
                if comb:
                    self.add(fact, ("cut", fact, comb))
                    self.add({**fact, None: 2**t}, ("round", len(self.facts.list) - 1, t, 2**t))
                    return

    def round_down(self, i, factor, a, t):
        """`factor * i` is `a` rounded down to a multiple of 2^t: it is at most the multiples that `a` is made of."""
        total, left = {i: factor, None: 0}, [a]
        while left:
            node = left.pop()
            found = self.nodes[node]
            if found[0] != "lit" and divides(self.nodes, self.divisors, node, t):
                total[node] = total.get(node, 0) - 1
            elif found[0] == "copy":
                left.append(found[1])
            elif found[:2] == ("bin", "add"):
                left += found[3:]
            else:
                total[None] -= self.bound(node)
        found = [total] if total[None] > -HUGE else []
        if len(total) > 2 and self.bound(a) < HUGE:
            found.append({i: factor, None: -self.bound(a)})
        # It also stays below a size that is such a multiple.
        found += [{i: factor, size: -1, None: 1} for size, tile in self.divisors if tile % 2**t == 0]
        for fact in found:
            comb = self.prove(fact)
            if comb:
                self.add(fact, ("cut", fact, comb))
                constant = -(-fact[None] // 2**t) * 2**t
                self.add({**fact, None: constant}, ("round", len(self.facts.list) - 1, t, constant))

    def strict_differences(self, needed):
        """A condition `x < a - b` in one line, so that it can be rounded."""
        if not self.divisors:
            return
        sizes = {size for size, _ in self.divisors}
        for _, _, condition in self.conditions:
            order = order_of(self.nodes, condition)
            if order is None or not order[0]:
                continue
            for i in needed:
                found = self.nodes[i]
                if found[:2] == ("bin", "sub") and i not in self.undecided:
                    if sizes & set(below_nodes(self.nodes, [found[3]])):
                        end = linear((1, None), (1, found[4]), (-1, found[3]))
                        for fact in (linear((1, order[3]), *((f, n) for n, f in end.items())), end):
                            if fact not in self.facts.list:
                                comb = self.prove(fact)
                                if comb:
                                    self.add(fact, ("cut", fact, comb))

    def round(self):
        sizes = {size for size, _ in self.divisors}
        if not sizes:
            return
        most = max(divisor for _, divisor in self.divisors).bit_length() - 1
        for number, fact in enumerate(list(self.facts.list)):
            if sizes & set(fact):
                constant = fact.get(None, 0)
                for t in range(most, 0, -1):
                    if constant % 2**t and multiples(self.nodes, self.divisors, fact, t):
                        rounded = -(-constant // 2**t) * 2**t
                        self.add({**fact, None: rounded}, ("round", number, t, rounded))
                        break
                    if not constant % 2**t and multiples(self.nodes, self.divisors, fact, t):
                        break


def shorten(nodes, known, setup, goal, tree):
    """A leaf without the steps that it does not need."""
    kind, steps, ends = tree
    ends = [ends] if kind == "absurd" else ends
    numbers = {}
    for place, step in enumerate(steps):
        if step[0] != "flag":
            numbers[len(numbers)] = place
    needed, left = set(), [number for _, parts in ends for _, number in parts]
    while left:
        number = left.pop()
        if number in needed:
            continue
        needed.add(number)
        step = steps[numbers[number]]
        if step[0] in ("rule", "guard"):
            left += [other for _, parts in step[-1] for _, other in parts]
        elif step[0] == "round":
            left.append(step[1])
        elif step[0] == "cut":
            left += [other for _, other in step[2][1]]
    order = {number: place for place, number in enumerate(sorted(needed))}
    move = lambda comb: (comb[0], [(factor, order[number]) for factor, number in comb[1]])

    def renumber(step):
        if step[0] in ("rule", "guard"):
            return (*step[:-1], [move(side) for side in step[-1]])
        if step[0] == "round":
            return ("round", order[step[1]], *step[2:])
        if step[0] == "cut":
            return ("cut", step[1], move(step[2]))
        return step

    inside = {numbers[number] for number in needed}
    kept = [renumber(step) for place, step in enumerate(steps) if place in inside or step[0] == "flag"]
    ends = [move(end) for end in ends]
    build = lambda steps: (kind, steps, ends[0] if kind == "absurd" else ends)
    for flag in [step for step in kept if step[0] == "flag"]:
        fewer = [step for step in kept if step is not flag]
        try:
            check(Nodes(nodes.nodes), known, setup, goal, build(fewer), set())
            kept = fewer
        except AssertionError:
            pass
    return build(kept)


class Search:
    LIMIT = 400

    def __init__(self, setup, goal, what, address):
        self.setup, self.goal, self.what, self.address = setup, goal, what, address
        self.tries = 0

    def leaf(self, nodes, known):
        goal_nodes = {node for fact in self.goal[0] for node in fact if node is not None}
        goal_nodes |= {node for node, _ in self.goal[1]}
        conditions = [value[0] for kind, value in known.values() if kind == "guard"]
        found = Leaf(nodes, known, self.setup, below_nodes(nodes, [*goal_nodes, *conditions], paths=False))
        self.last = found
        comb = found.prove(FALSE)
        if comb:
            tree = ("absurd", found.steps, comb)
        else:
            ends = [found.prove(fact) for fact in self.goal[0]]
            if None in ends or not all(divides(nodes, found.divisors, *each) for each in self.goal[1]):
                return None
            tree = ("leaf", found.steps, ends)
        return shorten(nodes, known, self.setup, self.goal, tree)

    def needs(self, nodes, known, tree, name):
        """Whether a certificate looks at node `name[1]`, or uses a condition that starts with this name."""
        used, fresh = set(), Nodes(nodes.nodes)
        check(fresh, known, self.setup, self.goal, tree, used)
        return name[0] == "split" and name[1] in fresh.seen or any(key[: len(name)] == name for key in used)

    def tree(self, nodes, known, depth):
        self.tries += 1
        if self.tries > self.LIMIT:
            return None
        facts = {}
        conditions = {key: value for key, (kind, value) in known.items() if kind == "guard"}
        for condition in conditions.values():
            facts[condition[0]] = condition[1]
            facts.setdefault(*norm(nodes, condition))

        def impossible(conditions):
            for condition, holds in conditions:
                node, expected = norm(nodes, (condition, holds))
                literal = nodes.literal(node)
                if facts.get(condition, holds) != holds or facts.get(node, expected) != expected:
                    return True
                if literal is not None and (literal != 0) != expected:
                    return True
            return False

        # A choice with one possible outcome costs no depth.
        for node in below_nodes(nodes, [*self.address, *(condition for condition, _ in conditions.values())]):
            found = alternatives(nodes, node)
            if found:
                wrong = [impossible(path) or node in facts and impossible([(value, facts[node])]) for path, value in found]
                if sum(wrong) >= len(wrong) - 1:
                    return self.split(nodes, known, node, depth, wrong)
        tree = self.leaf(nodes, known)
        if tree or depth == 0:
            return tree
        for kind, place in self.candidates(nodes, known, conditions, facts, self.last):
            if kind == "split":
                return self.split(nodes, known, place, depth - 1)
            return self.pair(nodes, known, kind, place, depth - 1)
        return None

    def split(self, nodes, known, node, depth, impossible=()):
        trees = []
        for place, (conditions, value) in enumerate(alternatives(nodes, node)):
            inside = nodes.replace(node, value)
            more = known | {("split", node, place, n): ("guard", condition) for n, condition in enumerate(conditions)}
            if impossible and impossible[place]:
                tree = self.leaf(inside, more)
            else:
                tree = self.tree(inside, more, depth)
            if tree is None:
                return None
            if not self.needs(inside, more, tree, ("split", node)):
                return tree
            trees.append(tree)
        return ("split", node, trees)

    def pair(self, nodes, known, kind, place, depth):
        if kind == "sign":
            _, _, _, a, b = nodes[place]
            cases = [("fact", below(b, a, 0)), ("fact", below(a, b, 1))]
        else:
            cases = [("guard", part) for part in options(nodes, known[place][1])]
        trees = []
        for number, case in enumerate(cases):
            more = known | {(kind, place, number): case}
            tree = self.tree(nodes, more, depth)
            if tree is None:
                return None
            if not self.needs(nodes, more, tree, (kind, place, number)):
                return tree
            trees.append(tree)
        return (kind, place, *trees)

    def candidates(self, nodes, known, conditions, facts, leaf):
        wanted = GOALS[self.what][0]
        for node in reversed(below_nodes(nodes, self.address, paths=False)):
            if alternatives(nodes, node) and leaf.bound(node) >= 2**12:
                yield "split", node
        signs = []
        for node in leaf.undecided:
            if ("sign", node, 0) not in known and ("sign", node, 1) not in known:
                inside = set(below_nodes(nodes, [node]))
                if inside & wanted:
                    signs.append((len(inside), node))
        yield from (("sign", node) for _, node in sorted(signs))
        # A choice between values that a comparison with the size needs.
        for condition in conditions.values():
            for node in below_nodes(nodes, [condition[0]], paths=False):
                if alternatives(nodes, node) and node != norm(nodes, condition)[0]:
                    if wanted & set(below_nodes(nodes, [node], paths=False)):
                        yield "split", node
        first, late = [], []
        for key, condition in conditions.items():
            node, holds = norm(nodes, condition)
            found = nodes[node]
            if found[0] == "phi" and holds and says_nothing(nodes, found[1]):
                continue
            inside = set(below_nodes(nodes, [node]))
            score = len(inside) - 100 * len(inside & (wanted | FLAGS))
            if found[0] in ("phi", "sel"):
                first.append((score, "split", node))
            elif options(nodes, condition) and not any(facts.get(part) == to for part, to in options(nodes, condition)):
                first.append((score, "either", key))
        late += [node for node in below_nodes(nodes, self.address) if alternatives(nodes, node)]
        for condition in conditions.values():
            node, _ = norm(nodes, condition)
            if nodes[node][0] not in ("phi", "sel"):
                late += [other for other in below_nodes(nodes, [node]) if alternatives(nodes, other)]
        yield from ((kind, place) for _, kind, place in sorted(first, key=lambda entry: entry[0]))
        yield from (("split", node) for node in late)


def says_nothing(nodes, found):
    """A choice between yes and yes that covers all cases."""
    if any(nodes.literal(value) != 1 for _, value in found):
        return False
    paths = [frozenset(conditions) for conditions, _ in found]
    flip = lambda path: frozenset((condition, not holds) for condition, holds in path)
    return frozenset() in paths or any(len(path) == 1 and flip(path) in paths for path in paths)


def joins_of(nodes, setup, known, address):
    """For each `or` in the address: the largest 2^t that divides one side. Guesses, like everything here."""
    joins, left = {}, list(address)
    leaf = Leaf(nodes, known, setup, [])
    while left:
        node = left.pop()
        found = nodes[node]
        if found[0] == "copy":
            left.append(found[1])
        elif found[0] == "sext":
            left.append(found[3])
        elif found[0] == "bin" and found[1] == "add":
            left += found[3:]
        elif found[0] == "bin" and found[1] == "or" and STRIDE in below_nodes(nodes, [node]):
            sides = [(t, swap) for t in range(1, 17) for swap in (False, True)
                     if divides(nodes, leaf.divisors, found[4] if swap else found[3], t)]
            if sides:
                joins[node] = max(sides)
                left += found[3:]
    return joins


def certificate(nodes, guards, address, count, setup):
    """(joins, {goal: tree}) or None. Conditions are named ("site", number)."""
    nodes = Nodes(list(nodes))
    known = {("site", number): ("guard", guard) for number, guard in enumerate(guards)}
    joins = joins_of(nodes, setup, known, address)
    parts = address_parts(nodes, joins, address)
    goals = {"row": ([parts.row_goal()], []), "column": ([parts.column_goal(count)], [])}
    if parts.joins:
        goals["join"] = parts.join_goal()
    trees = {}
    for what, goal in goals.items():
        plus, minus = GOALS[what]
        inside = {key: set(below_nodes(nodes, [value[0]])) for key, (_, value) in known.items()}
        likely = {key: value for key, value in known.items() if not inside[key] & minus or inside[key] & plus}
        for some in (likely, known):
            trees[what] = Search(setup, goal, what, address).tree(nodes, some, 12)
            if trees[what] or len(some) == len(known):
                break
        if trees[what] is None:
            return None
    return joins, trees
