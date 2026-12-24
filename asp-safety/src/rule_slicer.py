"""Runtime predicate-level rule slicing for the ASP catalog.

This module builds a conservative, semantics-preserving specialized
catalog for one concrete check.  The input is the already-expanded
catalog blob (the same blob ``TrajectoryChecker`` loads into Clingo);
the output is a smaller ASP program containing only clauses that can
affect shown atoms or constraints for the effective set of emitted
fact predicates.

The analysis is intentionally conservative:

* A clause whose positive body contains a predicate that cannot have
  any ground atom is vacuously false and is removed.
* A clause with a closed anonymous negation ``not p(_, ...)`` is
  removed only when ``p`` is guaranteed nonempty by ground facts
  (emitted effective facts or bodyless fact clauses).
* Clauses whose head is not reachable from a ``#show`` target (via
  positive, negative, or aggregate body references) are removed.
* Headless integrity constraints are kept unless provably vacuous.
* Any unsupported statement (choice, external, theory, weak
  constraint, ``#show`` term, ...) disables slicing and returns
  ``None`` so the caller falls back to the full blob.

The emitted fact signatures passed to :meth:`RuleSlicer.slice` must be
*effective*: a predicate is present only when at least one emitted
fact survives Clingo's grounder.  That matters for unquoted ids with
arithmetic-looking characters (for example CARLA lane id
``carla_r1_l-1``): Clingo discards those facts, so rules guarded by
their absence stay live.
"""

import hashlib
import re
import threading
from collections import OrderedDict, defaultdict
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

try:  # pragma: no cover - import style used by the rest of src/
    import clingo.ast as _ast
except Exception:  # pragma: no cover
    _ast = None


def _sig(name: str, arity: int) -> str:
    return f"{name}/{arity}"


def _sig_of_function(fn) -> str:
    return _sig(fn.name, len(fn.arguments))


_ATOM_RE = re.compile(r"([a-z_][A-Za-z0-9_']*)\s*\(")
_ZERO_ATOM_RE = re.compile(r"^[a-z_][A-Za-z0-9_']*$")
_SHOW_RE = re.compile(
    r"^#show\s+([a-z_][A-Za-z0-9_']*)\s*/\s*(\d+)\s*\.\s*$"
)
_STMT_DOT_RE = re.compile(r"(?<!\.)\.(?!\.)")


def _strip_comments(text: str) -> str:
    return re.sub(r"%[^\n]*", lambda m: " " * len(m.group(0)), text)


def _split_top(s: str, sep: str = ","):
    parts = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def _split_head_body(stmt: str):
    depth = 0
    for i in range(len(stmt) - 1):
        ch = stmt[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and stmt[i : i + 2] == ":-":
            return stmt[:i], stmt[i + 2 :]
    return stmt, None


def _parse_atom_lit(lit: str):
    s = lit.strip()
    neg = False
    if s.startswith("not") and (
        len(s) == 3 or not (s[3].isalnum() or s[3] == "_")
    ):
        neg = True
        s = s[3:].strip()
    m = _ATOM_RE.match(s)
    if not m:
        if _ZERO_ATOM_RE.match(s):
            return neg, s, []
        return None
    name = m.group(1)
    start = m.end() - 1
    depth = 0
    end = None
    for i in range(start, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None or s[end + 1 :].strip():
        return None
    argstr = s[start + 1 : end]
    args = _split_top(argstr) if argstr.strip() else []
    return neg, name, [a.strip() for a in args]


def _extract_atoms_from_text(text: str):
    out = []
    for m in _ATOM_RE.finditer(text):
        start = m.end() - 1
        depth = 0
        end = None
        for i in range(start, len(text)):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return None
        argstr = text[start + 1 : end]
        args = _split_top(argstr) if argstr.strip() else []
        out.append((m.group(1), len(args)))
    return out


_PARSED_CACHE: "OrderedDict[str, Tuple]" = OrderedDict()
_PARSED_CACHE_LOCK = threading.Lock()
_PARSED_CACHE_ENTRIES = 8


class RuleSlicer:
    """Parse one catalog blob and produce exact predicate slices."""

    def __init__(self, blob: str, cache_entries: int = 64):
        self.blob = blob
        self.supported = False
        self.clauses: List[Dict] = []
        self.statements: List[Tuple[str, object]] = []
        self.show_sigs: Set[str] = set()
        self.fact_heads: Set[str] = set()
        self._slice_cache: "OrderedDict[FrozenSet[str], Tuple[str, FrozenSet[str]]]" = (
            OrderedDict()
        )
        self._slice_cache_entries = max(1, int(cache_entries))
        digest = hashlib.sha1(blob.encode()).hexdigest()
        with _PARSED_CACHE_LOCK:
            cached = _PARSED_CACHE.get(digest)
            if cached is not None:
                _PARSED_CACHE.move_to_end(digest)
        if cached is not None:
            (
                self.supported,
                self.clauses,
                self.statements,
                self.show_sigs,
                self.fact_heads,
            ) = cached
            return
        self._parse()
        with _PARSED_CACHE_LOCK:
            _PARSED_CACHE[digest] = (
                self.supported,
                self.clauses,
                self.statements,
                self.show_sigs,
                self.fact_heads,
            )
            while len(_PARSED_CACHE) > _PARSED_CACHE_ENTRIES:
                _PARSED_CACHE.popitem(last=False)

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    def _parse(self) -> None:
        if self._parse_fast():
            return
        self._parse_ast()

    def _parse_fast(self) -> bool:
        try:
            return self._parse_fast_inner()
        except Exception:
            self.clauses = []
            self.statements = []
            self.show_sigs = set()
            self.fact_heads = set()
            return False

    def _parse_fast_inner(self) -> bool:
        blob = self.blob
        if "'" in blob or '"' in blob:
            raise ValueError("quoted terms require AST fallback")
        code = _strip_comments(blob)
        stmts = []
        last = 0
        start = 0
        depth = 0
        for m in _STMT_DOT_RE.finditer(code):
            p = m.start()
            chunk = code[last:p]
            depth += (
                chunk.count("(")
                + chunk.count("[")
                + chunk.count("{")
                - chunk.count(")")
                - chunk.count("]")
                - chunk.count("}")
            )
            if depth == 0:
                stmts.append((start, p + 1))
                start = p + 1
            last = p + 1
        if code[last:].strip():
            raise ValueError("unterminated trailing statement")

        clauses = []
        statements = []
        show_sigs = set()
        fact_heads = set()
        for start, end in stmts:
            raw = blob[start:end]
            stmt = code[start:end].strip()
            if not stmt:
                continue
            if stmt.startswith("#"):
                m = _SHOW_RE.match(stmt)
                if not m:
                    raise ValueError("unsupported directive")
                show_sigs.add(_sig(m.group(1), int(m.group(2))))
                statements.append(("show", raw))
                continue
            if not stmt.endswith("."):
                raise ValueError("unterminated statement")
            core = stmt[:-1].strip()
            head_txt, body_txt = _split_head_body(core)
            head_sig = None
            head_txt = head_txt.strip()
            if head_txt:
                pa = _parse_atom_lit(head_txt)
                if pa is None or pa[0]:
                    raise ValueError("unsupported head")
                _, name, args = pa
                head_sig = _sig(name, len(args))
            pos = []
            neg = []
            refs = []
            closed_neg = []
            if body_txt is not None:
                body_txt = body_txt.strip()
                if not body_txt:
                    raise ValueError("empty constraint body")
                for lit in _split_top(body_txt):
                    lit = lit.strip()
                    if not lit:
                        raise ValueError("empty body literal")
                    pa = _parse_atom_lit(lit)
                    if pa is not None:
                        isneg, name, args = pa
                        sig = _sig(name, len(args))
                        refs.append((sig, "neg" if isneg else "pos"))
                        if isneg:
                            neg.append(sig)
                            if len(args) == 0 or all(
                                a == "_" for a in args
                            ):
                                closed_neg.append(sig)
                        else:
                            pos.append(sig)
                        continue
                    if lit.startswith("not") and (
                        len(lit) == 3
                        or not (lit[3].isalnum() or lit[3] == "_")
                    ):
                        raise ValueError("unsupported negative literal")
                    if "{" in lit:
                        b = lit.find("{")
                        e = lit.rfind("}")
                        if e < b:
                            raise ValueError("unbalanced aggregate")
                        atoms = _extract_atoms_from_text(lit[b + 1 : e])
                        if atoms is None:
                            raise ValueError("bad aggregate")
                        refs.extend(
                            (_sig(nm, ar), "agg") for nm, ar in atoms
                        )
                if head_sig is None and not pos and not refs:
                    # `:- comparison.` is not used by the catalog; let
                    # the AST path decide.
                    pass
            else:
                if head_sig is None:
                    raise ValueError("empty fact")
            cid = len(clauses)
            clauses.append(
                {
                    "id": cid,
                    "head": head_sig,
                    "pos": pos,
                    "neg": neg,
                    "refs": refs,
                    "closed_neg": closed_neg,
                    "is_fact": body_txt is None,
                    "raw": raw,
                }
            )
            statements.append(("clause", cid))
            if body_txt is None and head_sig:
                fact_heads.add(head_sig)
        if not clauses:
            return False
        self.clauses = clauses
        self.statements = statements
        self.show_sigs = show_sigs
        self.fact_heads = fact_heads
        self.supported = True
        return True

    def _parse_ast(self) -> None:
        if _ast is None:
            return
        try:
            nodes = []
            _ast.parse_string(self.blob, lambda n: nodes.append(n))
        except Exception:
            return

        lines = self.blob.splitlines(keepends=True)
        starts = [0]
        for line in lines:
            starts.append(starts[-1] + len(line))

        def _raw(node) -> str:
            loc = node.location
            bl, bc = loc.begin.line, loc.begin.column
            el, ec = loc.end.line, loc.end.column
            if bl < 1 or el < bl:
                return ""
            start = starts[bl - 1] + (bc - 1)
            end = starts[el - 1] + (ec - 1)
            return self.blob[start:end]

        supported = True
        for node in nodes:
            at = node.ast_type
            if at == _ast.ASTType.Program:
                # Default "#program base." wrapper emitted by parse_string.
                continue
            if at == _ast.ASTType.Comment:
                continue
            if at == _ast.ASTType.ShowSignature:
                raw = _raw(node)
                if not raw.strip():
                    supported = False
                    break
                self.show_sigs.add(_sig(node.name, node.arity))
                self.statements.append(("show", raw))
                continue
            if at != _ast.ASTType.Rule:
                supported = False
                break

            raw = _raw(node)
            if not raw.strip():
                supported = False
                break
            head_sig = None
            head = node.head
            if head is not None:
                if head.ast_type != _ast.ASTType.Literal:
                    supported = False
                    break
                atom = head.atom
                if atom.ast_type != _ast.ASTType.SymbolicAtom:
                    supported = False
                    break
                sym = atom.symbol
                if sym.ast_type != _ast.ASTType.Function:
                    supported = False
                    break
                head_sig = _sig_of_function(sym)

            pos: List[str] = []
            neg: List[str] = []
            refs: List[Tuple[str, str]] = []
            closed_neg: List[str] = []

            def _collect_condition(lit, out: List[str]) -> bool:
                atom = lit.atom
                if atom.ast_type == _ast.ASTType.SymbolicAtom:
                    sym = atom.symbol
                    if sym.ast_type != _ast.ASTType.Function:
                        return False
                    out.append(_sig_of_function(sym))
                    return True
                if atom.ast_type == _ast.ASTType.BodyAggregate:
                    for el in atom.elements:
                        for cond in el.condition:
                            if not _collect_condition(cond, out):
                                return False
                    return True
                if atom.ast_type == _ast.ASTType.ConditionalLiteral:
                    for cond in atom.condition:
                        if not _collect_condition(cond, out):
                            return False
                    return True
                if atom.ast_type == _ast.ASTType.Comparison:
                    return True
                return False

            for lit in node.body:
                if lit.ast_type != _ast.ASTType.Literal:
                    supported = False
                    break
                atom = lit.atom
                sign = int(lit.sign)
                if atom.ast_type == _ast.ASTType.SymbolicAtom:
                    sym = atom.symbol
                    if sym.ast_type != _ast.ASTType.Function:
                        supported = False
                        break
                    s = _sig_of_function(sym)
                    polarity = "pos" if sign == 0 else "neg"
                    refs.append((s, polarity))
                    if sign == 0:
                        pos.append(s)
                    else:
                        neg.append(s)
                        args = sym.arguments
                        if len(args) == 0 or all(
                            a.ast_type == _ast.ASTType.Variable
                            and str(a.name) == "_"
                            for a in args
                        ):
                            closed_neg.append(s)
                elif atom.ast_type == _ast.ASTType.BodyAggregate:
                    if sign != 0:
                        supported = False
                        break
                    tmp: List[str] = []
                    for el in atom.elements:
                        for cond in el.condition:
                            if not _collect_condition(cond, tmp):
                                supported = False
                                break
                        if not supported:
                            break
                    if not supported:
                        break
                    refs.extend((s, "agg") for s in tmp)
                elif atom.ast_type == _ast.ASTType.ConditionalLiteral:
                    if sign != 0:
                        supported = False
                        break
                    tmp = []
                    for cond in atom.condition:
                        if not _collect_condition(cond, tmp):
                            supported = False
                            break
                    if not supported:
                        break
                    refs.extend((s, "agg") for s in tmp)
                elif atom.ast_type == _ast.ASTType.Comparison:
                    # Comparisons only constrain arithmetic/variables.
                    pass
                else:
                    supported = False
                    break
            if not supported:
                break

            is_fact = len(node.body) == 0
            if head_sig is None and is_fact:
                supported = False
                break
            cid = len(self.clauses)
            self.clauses.append(
                {
                    "id": cid,
                    "head": head_sig,
                    "pos": pos,
                    "neg": neg,
                    "refs": refs,
                    "closed_neg": closed_neg,
                    "is_fact": is_fact,
                    "raw": raw,
                }
            )
            self.statements.append(("clause", cid))
            if is_fact and head_sig:
                self.fact_heads.add(head_sig)

        self.supported = bool(supported and self.clauses)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------
    def _select(self, emitted_sigs: Iterable[str]) -> Tuple[Set[int], Set[str]]:
        clauses = self.clauses
        emitted = set(emitted_sigs)
        active = {c["id"] for c in clauses}
        fact_heads = self.fact_heads
        show_sigs = self.show_sigs

        while True:
            # Over-approximate predicates that can have any ground atom.
            ne = set(emitted) | set(fact_heads)
            changed = True
            while changed:
                changed = False
                for c in clauses:
                    if c["id"] not in active or c["is_fact"]:
                        continue
                    h = c["head"]
                    if not h:
                        continue
                    if all(p in ne for p in c["pos"]):
                        if h not in ne:
                            ne.add(h)
                            changed = True

            guaranteed = set(emitted) | set(fact_heads)
            to_remove: Set[int] = set()
            for c in clauses:
                cid = c["id"]
                if cid not in active or c["is_fact"]:
                    continue
                if any(p not in ne for p in c["pos"]):
                    to_remove.add(cid)
                    continue
                if any(p in guaranteed for p in c["closed_neg"]):
                    to_remove.add(cid)
                    continue

            deps: Dict[str, Set[str]] = defaultdict(set)
            for c in clauses:
                if c["id"] not in active:
                    continue
                h = c["head"]
                if not h:
                    continue
                for s, _pol in c["refs"]:
                    deps[h].add(s)

            reach: Set[str] = set()
            stack = list(show_sigs)
            while stack:
                p = stack.pop()
                if p in reach:
                    continue
                reach.add(p)
                for q in deps.get(p, ()):
                    if q not in reach:
                        stack.append(q)

            for c in clauses:
                cid = c["id"]
                if cid not in active or c["is_fact"]:
                    continue
                h = c["head"]
                if h and h not in reach:
                    to_remove.add(cid)

            if not to_remove:
                used = set(show_sigs)
                for c in clauses:
                    if c["id"] in active:
                        for s, _pol in c["refs"]:
                            used.add(s)
                return active, used
            active -= to_remove

    def _build(self, active: Set[int]) -> str:
        parts: List[str] = []
        for kind, value in self.statements:
            if kind == "clause":
                if value in active:
                    parts.append(self.clauses[value]["raw"])
            else:
                parts.append(value)
        return "\n".join(parts) + "\n"

    def slice_with_used(
        self, emitted_sigs: Iterable[str]
    ) -> Optional[Tuple[str, FrozenSet[str]]]:
        """Return ``(specialized_blob, used_predicates)`` or ``None``."""
        if not self.supported:
            return None
        key = frozenset(emitted_sigs)
        cached = self._slice_cache.get(key)
        if cached is not None:
            self._slice_cache.move_to_end(key)
            return cached
        active, used = self._select(key)
        result = (self._build(active), frozenset(used))
        self._slice_cache[key] = result
        while len(self._slice_cache) > self._slice_cache_entries:
            self._slice_cache.popitem(last=False)
        return result

    def slice(self, emitted_sigs: Iterable[str]) -> Optional[str]:
        """Return the specialized blob or ``None`` when unsupported."""
        result = self.slice_with_used(emitted_sigs)
        if result is None:
            return None
        return result[0]
