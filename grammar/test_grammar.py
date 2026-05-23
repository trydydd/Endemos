"""Pure-Python GBNF validator and tests for grammar/tools.gbnf.

No model, no llama.cpp binary, no GPU required.  Parses the grammar into an
AST and walks it with a backtracking generator-based matcher that correctly
simulates llama.cpp's NFA behaviour.

WHY BACKTRACKING IS REQUIRED
─────────────────────────────
llama.cpp does not validate strings with a greedy top-down parser.  It runs
an NFA that simultaneously tracks all valid parse states token-by-token.  For
think_char* and response_char* — which allow '<' after the grammar fix — a
greedy matcher would consume the closing tag as content and declare the input
invalid.  The NFA has no such problem because it tracks "inside content" and
"at start of closing tag" as concurrent states.

The _gen() method below yields every valid end position (not just the greedy
one), so outer sequence rules can backtrack to a shorter match when the greedy
one leaves nothing for the suffix.  This replicates the NFA's behaviour without
actually building one.

Covers:
  - Every tool type (correct inputs accepted)
  - Optional 'recursive' field in list_dir
  - mkdir (new tool)
  - '<' character in think/response blocks (the char-class fix)
  - Required-field enforcement
  - Unknown tools and malformed JSON rejected
  - Free text without tags rejected
"""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, Callable, Generator, Optional

GRAMMAR_PATH = Path(__file__).resolve().parent / "tools.gbnf"

# ── AST nodes ─────────────────────────────────────────────────────────────────


class _Lit:
    __slots__ = ("s",)
    def __init__(self, s: str) -> None: self.s = s


class _CC:  # character class
    __slots__ = ("fn",)
    def __init__(self, fn: Callable[[str], bool]) -> None: self.fn = fn


class _Ref:
    __slots__ = ("name",)
    def __init__(self, name: str) -> None: self.name = name


class _Seq:
    __slots__ = ("items",)
    def __init__(self, items: list) -> None: self.items = items


class _Alt:
    __slots__ = ("exprs",)
    def __init__(self, exprs: list) -> None: self.exprs = exprs


class _Q:  # quantifier: ?, *, +
    __slots__ = ("expr", "q")
    def __init__(self, expr: Any, q: str) -> None:
        self.expr = expr
        self.q = q


# ── Low-level helpers ─────────────────────────────────────────────────────────

_ESCAPE_MAP = {
    "n": "\n", "r": "\r", "t": "\t",
    "\\": "\\", '"': '"', "/": "/", "b": "\b", "f": "\f",
}


def _read_code(src: str, i: int) -> tuple[int, int]:
    """Read one GBNF-escaped code point from src[i]; return (code, next_i)."""
    if src[i] != "\\":
        return ord(src[i]), i + 1
    c = src[i + 1]
    if c == "u":
        return int(src[i + 2:i + 6], 16), i + 6
    return ord(_ESCAPE_MAP.get(c, c)), i + 2


def _parse_char_class(src: str, i: int) -> tuple[_CC, int]:
    """Parse [...] starting at i (after '[')."""
    negate = i < len(src) and src[i] == "^"
    if negate:
        i += 1
    singles: list[int] = []
    ranges: list[tuple[int, int]] = []
    while i < len(src) and src[i] != "]":
        lo, i = _read_code(src, i)
        if i < len(src) and src[i] == "-" and i + 1 < len(src) and src[i + 1] != "]":
            hi, i = _read_code(src, i + 1)
            ranges.append((lo, hi))
        else:
            singles.append(lo)
    if i < len(src):
        i += 1  # consume ']'
    s_set = frozenset(singles)

    def fn(c: str) -> bool:
        v = ord(c)
        hit = v in s_set or any(a <= v <= b for a, b in ranges)
        return (not hit) if negate else hit

    return _CC(fn), i


def _parse_string_lit(src: str, i: int) -> tuple[str, int]:
    """Parse "..." starting at i (after the opening quote)."""
    parts: list[str] = []
    while i < len(src) and src[i] != '"':
        if src[i] == "\\":
            c = src[i + 1]
            if c == "u":
                parts.append(chr(int(src[i + 2:i + 6], 16)))
                i += 6
            else:
                parts.append(_ESCAPE_MAP.get(c, c))
                i += 2
        else:
            parts.append(src[i])
            i += 1
    return "".join(parts), i + 1  # +1 skips closing '"'


# ── Tokeniser ─────────────────────────────────────────────────────────────────

def _tokenize(body: str) -> list[tuple]:
    toks: list[tuple] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch in " \t":
            i += 1
        elif ch in "|()":
            toks.append((ch,))
            i += 1
        elif ch in "?*+":
            toks.append((ch,))
            i += 1
        elif ch == '"':
            s, i = _parse_string_lit(body, i + 1)
            toks.append(("L", s))
        elif ch == "[":
            cc, i = _parse_char_class(body, i + 1)
            toks.append(("C", cc))
        elif ch.isalpha() or ch == "_":
            j = i
            while j < len(body) and (body[j].isalnum() or body[j] in "_-"):
                j += 1
            toks.append(("R", body[i:j]))
            i = j
        else:
            i += 1
    return toks


# ── Recursive-descent grammar parser ─────────────────────────────────────────

def _p_alt(t: list, p: int) -> tuple[Any, int]:
    node, p = _p_seq(t, p)
    parts = [node]
    while p < len(t) and t[p][0] == "|":
        s, p = _p_seq(t, p + 1)
        parts.append(s)
    return (_Alt(parts) if len(parts) > 1 else parts[0]), p


def _p_seq(t: list, p: int) -> tuple[Any, int]:
    items = []
    while p < len(t) and t[p][0] not in ("|", ")"):
        item, p = _p_quant(t, p)
        items.append(item)
    return (_Seq(items) if len(items) > 1 else items[0]), p


def _p_quant(t: list, p: int) -> tuple[Any, int]:
    atom, p = _p_atom(t, p)
    if p < len(t) and t[p][0] in ("?", "*", "+"):
        return _Q(atom, t[p][0]), p + 1
    return atom, p


def _p_atom(t: list, p: int) -> tuple[Any, int]:
    tok = t[p]
    if tok[0] == "(":
        e, p = _p_alt(t, p + 1)
        return e, p + 1  # consume ')'
    if tok[0] == "L":
        return _Lit(tok[1]), p + 1
    if tok[0] == "C":
        return tok[1], p + 1
    if tok[0] == "R":
        return _Ref(tok[1]), p + 1
    raise SyntaxError(f"Unexpected token {tok!r}")


def parse_gbnf(text: str) -> dict[str, Any]:
    """Parse a GBNF grammar string into a rule-name → AST dict."""
    rules: dict[str, Any] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "::=" not in line:
            continue
        name, _, body = line.partition("::=")
        toks = _tokenize(body.strip())
        if toks:
            ast, _ = _p_alt(toks, 0)
            rules[name.strip()] = ast
    return rules


# ── Backtracking generator matcher ───────────────────────────────────────────
#
# _gen(node, s, p) yields every valid end position for node matching s[p:],
# in greedy-first order.  Crucially this is NOT a greedy-only matcher.
#
# Why backtracking matters here:
#   response_text = response_char*  (response_char allows '<' after the fix)
#   response_block = "<response>" response_text "</response>"
#
# A greedy matcher would consume the closing tag inside response_char* and
# then fail to match "</response>".  By yielding all possible end positions
# for *, _gen_seq can use the greedy result first, and if the suffix fails,
# silently try shorter matches until "</response>" lines up.  This exactly
# models how llama.cpp's NFA simultaneously tracks "still in content" and
# "at the start of the closing tag" states.


class GBNFMatcher:
    """Walk a parsed GBNF grammar and accept/reject complete strings."""

    def __init__(self, rules: dict[str, Any]) -> None:
        self._r = rules

    def matches(self, s: str, start: str = "root") -> bool:
        """Return True iff s is fully consumed by rule `start`."""
        return any(p == len(s) for p in self._gen(self._r[start], s, 0))

    # ── core generator ────────────────────────────────────────────────────────

    def _gen(self, node: Any, s: str, p: int) -> Generator[int, None, None]:
        """Yield all valid end positions for node matching s[p:]."""

        if isinstance(node, _Lit):
            if s.startswith(node.s, p):
                yield p + len(node.s)

        elif isinstance(node, _CC):
            if p < len(s) and node.fn(s[p]):
                yield p + 1

        elif isinstance(node, _Ref):
            rule = self._r.get(node.name)
            if rule is None:
                raise KeyError(f"Unknown grammar rule: {node.name!r}")
            yield from self._gen(rule, s, p)

        elif isinstance(node, _Seq):
            yield from self._gen_seq(node.items, s, p)

        elif isinstance(node, _Alt):
            # Try every alternative; yield all successes (union, not ordered choice).
            # Using union rather than ordered choice is correct for a *validator*:
            # we want to know if any parse succeeds, which is equivalent to what
            # llama.cpp's NFA computes.
            for expr in node.exprs:
                yield from self._gen(expr, s, p)

        elif isinstance(node, _Q):
            if node.q == "?":
                yield from self._gen(node.expr, s, p)  # matched
                yield p                                  # empty match
            elif node.q == "*":
                yield from self._gen_star(node.expr, s, p)
            elif node.q == "+":
                for q in self._gen(node.expr, s, p):          # at least one match
                    yield from self._gen_star(node.expr, s, q)  # then zero or more

    def _gen_seq(self, items: list, s: str, p: int) -> Generator[int, None, None]:
        """Yield all end positions for a sequence, trying all combinations."""
        if not items:
            yield p
            return
        for q in self._gen(items[0], s, p):
            yield from self._gen_seq(items[1:], s, q)

    def _gen_star(self, expr: Any, s: str, p: int) -> Generator[int, None, None]:
        """Yield all end positions for expr* — greedy-first (longest to shortest).

        Build the greedy chain (consume as many expr as possible), then yield
        positions from longest to shortest.  This lets _gen_seq try the greedy
        result first and fall back to shorter matches without re-running the
        inner expression, keeping complexity linear in the match length.
        """
        positions = [p]
        cur = p
        while True:
            nxt = next(self._gen(expr, s, cur), None)
            if nxt is None or nxt == cur:
                break
            cur = nxt
            positions.append(cur)
        yield from reversed(positions)


# ── Tests ─────────────────────────────────────────────────────────────────────


class GrammarTest(unittest.TestCase):
    """Validate grammar/tools.gbnf accepts and rejects strings correctly."""

    @classmethod
    def setUpClass(cls) -> None:
        text = GRAMMAR_PATH.read_text(encoding="utf-8")
        cls.m = GBNFMatcher(parse_gbnf(text))

    def ok(self, s: str) -> None:
        self.assertTrue(self.m.matches(s), f"Expected VALID but rejected:\n  {s!r}")

    def bad(self, s: str) -> None:
        self.assertFalse(self.m.matches(s), f"Expected INVALID but accepted:\n  {s!r}")

    # ── every tool type ───────────────────────────────────────────────────────

    def test_write_file(self) -> None:
        self.ok('<tool>{"tool":"write_file","path":"hello.py","content":"print(1)"}</tool>')

    def test_write_file_multiline_content(self) -> None:
        # \n inside a JSON string is backslash + n — valid via the escape rule
        self.ok(r'<tool>{"tool":"write_file","path":"a.py","content":"def f():\n    pass"}</tool>')

    def test_read_file(self) -> None:
        self.ok('<tool>{"tool":"read_file","path":"hello.py"}</tool>')

    def test_patch_file(self) -> None:
        self.ok('<tool>{"tool":"patch_file","path":"x.py","old_str":"foo","new_str":"bar"}</tool>')

    def test_delete_file(self) -> None:
        self.ok('<tool>{"tool":"delete_file","path":"old.py"}</tool>')

    def test_list_dir_without_recursive(self) -> None:
        self.ok('<tool>{"tool":"list_dir","path":"."}</tool>')

    def test_list_dir_recursive_true(self) -> None:
        self.ok('<tool>{"tool":"list_dir","path":".","recursive":true}</tool>')

    def test_list_dir_recursive_false(self) -> None:
        self.ok('<tool>{"tool":"list_dir","path":"src","recursive":false}</tool>')

    def test_move_file(self) -> None:
        self.ok('<tool>{"tool":"move_file","src":"old.py","dst":"new.py"}</tool>')

    def test_mkdir(self) -> None:
        self.ok('<tool>{"tool":"mkdir","path":"src/utils"}</tool>')

    def test_run_cmd_no_workdir(self) -> None:
        self.ok('<tool>{"tool":"run_cmd","command":"ls -la"}</tool>')

    def test_run_cmd_with_workdir(self) -> None:
        self.ok('<tool>{"tool":"run_cmd","command":"pytest","workdir":"tests"}</tool>')

    # ── response block ────────────────────────────────────────────────────────

    def test_response_simple(self) -> None:
        self.ok("<response>Done. Created hello.py.</response>")

    def test_response_with_less_than(self) -> None:
        # Core fix: < must be allowed in response blocks
        self.ok("<response>Use a < b to compare, or x > y for the reverse.</response>")

    def test_response_with_code_fence(self) -> None:
        self.ok("<response>Run `python3 app.py` to start.</response>")

    def test_empty_response_is_valid(self) -> None:
        # response_char* means zero or more — empty is allowed by the grammar
        self.ok("<response></response>")

    # ── think blocks (removed from grammar) ──────────────────────────────────
    # <think> blocks were removed: think_char matched any char including "<",
    # making the NFA treat every token as valid inside the block and leaving
    # the grammar unconstrained during live generation even though offline
    # post-hoc validation correctly rejected malformed strings.
    # The model reasons internally; exposed think tokens are not needed.

    def test_think_then_tool(self) -> None:
        # <think> prefix is no longer part of the grammar — must be rejected.
        self.bad(
            '<think>I should create the file first.</think>'
            '<tool>{"tool":"write_file","path":"a.py","content":"x=1"}</tool>'
        )

    def test_think_then_response(self) -> None:
        # <think> prefix is no longer part of the grammar — must be rejected.
        self.bad(
            "<think>The user wants a summary.</think>"
            "<response>Here is the summary.</response>"
        )

    def test_think_with_less_than(self) -> None:
        # Was testing < inside think blocks; think blocks are now gone entirely.
        self.bad(
            "<think>if a < b then we need to swap</think>"
            "<response>done</response>"
        )

    def test_think_with_generics(self) -> None:
        # Was testing generics inside think blocks; think blocks are now gone.
        self.bad(
            "<think>A List<str> parameter would work here.</think>"
            "<response>Using List[str] in Python.</response>"
        )

    # ── whitespace tolerance ──────────────────────────────────────────────────

    def test_leading_trailing_whitespace(self) -> None:
        self.ok('  <tool>{"tool":"read_file","path":"x"}</tool>  ')

    def test_whitespace_inside_json(self) -> None:
        self.ok('<tool>{ "tool" : "read_file" , "path" : "x" }</tool>')

    # ── rejection cases ───────────────────────────────────────────────────────

    def test_free_text_rejected(self) -> None:
        self.bad("Just write a hello world function for me.")

    def test_unknown_tool_rejected(self) -> None:
        self.bad('<tool>{"tool":"explode","path":"x"}</tool>')

    def test_write_file_missing_content_rejected(self) -> None:
        # grammar enforces both path and content fields
        self.bad('<tool>{"tool":"write_file","path":"x.py"}</tool>')

    def test_write_file_wrong_field_order_rejected(self) -> None:
        # grammar fixes key order: tool, path, content
        self.bad('<tool>{"tool":"write_file","content":"hello","path":"x.py"}</tool>')

    def test_malformed_json_unquoted_key_rejected(self) -> None:
        self.bad('<tool>{tool:"write_file",path:"x"}</tool>')

    def test_two_tool_blocks_rejected(self) -> None:
        self.bad(
            '<tool>{"tool":"read_file","path":"a"}</tool>'
            '<tool>{"tool":"read_file","path":"b"}</tool>'
        )

    def test_empty_string_rejected(self) -> None:
        self.bad("")

    def test_bare_think_no_followup_rejected(self) -> None:
        # root requires a tool or response block after think
        self.bad("<think>some thought</think>")

    # ── required-field rejections for each tool ───────────────────────────────

    def test_read_file_missing_path_rejected(self) -> None:
        self.bad('<tool>{"tool":"read_file"}</tool>')

    def test_delete_file_missing_path_rejected(self) -> None:
        self.bad('<tool>{"tool":"delete_file"}</tool>')

    def test_mkdir_missing_path_rejected(self) -> None:
        self.bad('<tool>{"tool":"mkdir"}</tool>')

    def test_move_file_missing_src_rejected(self) -> None:
        # dst provided but src missing — grammar requires both in order
        self.bad('<tool>{"tool":"move_file","dst":"b.py"}</tool>')

    def test_move_file_missing_dst_rejected(self) -> None:
        # src provided but dst missing
        self.bad('<tool>{"tool":"move_file","src":"a.py"}</tool>')

    def test_patch_file_missing_new_str_rejected(self) -> None:
        # old_str present but new_str absent
        self.bad('<tool>{"tool":"patch_file","path":"x.py","old_str":"foo"}</tool>')

    def test_run_cmd_missing_command_rejected(self) -> None:
        self.bad('<tool>{"tool":"run_cmd"}</tool>')

    def test_run_cmd_workdir_only_rejected(self) -> None:
        # workdir is optional but command is required — omitting command is invalid
        self.bad('<tool>{"tool":"run_cmd","workdir":"tests"}</tool>')

    # ── field-order violation rejections ──────────────────────────────────────
    # The grammar fixes key order per tool; any permutation is rejected.

    def test_patch_file_wrong_order_rejected(self) -> None:
        # required order: path, old_str, new_str
        self.bad('<tool>{"tool":"patch_file","old_str":"foo","path":"x.py","new_str":"bar"}</tool>')

    def test_move_file_wrong_order_rejected(self) -> None:
        # required order: src, dst
        self.bad('<tool>{"tool":"move_file","dst":"b.py","src":"a.py"}</tool>')

    def test_run_cmd_workdir_wrong_order_rejected(self) -> None:
        # required order: command, workdir
        self.bad('<tool>{"tool":"run_cmd","workdir":"tests","command":"pytest"}</tool>')

    # ── list_dir boolean type enforcement ─────────────────────────────────────

    def test_list_dir_recursive_string_rejected(self) -> None:
        # "yes" is a string, not a JSON boolean; grammar only allows true|false
        self.bad('<tool>{"tool":"list_dir","path":".","recursive":"yes"}</tool>')

    def test_list_dir_recursive_number_rejected(self) -> None:
        # 1 is a number; grammar requires bool ::= "true" | "false"
        self.bad('<tool>{"tool":"list_dir","path":".","recursive":1}</tool>')

    def test_list_dir_recursive_python_bool_rejected(self) -> None:
        # Python/YAML capitalisation True is not valid JSON boolean
        self.bad('<tool>{"tool":"list_dir","path":".","recursive":True}</tool>')

    # ── invalid JSON string escape sequences ──────────────────────────────────

    def test_invalid_unicode_escape_rejected(self) -> None:
        # \uGGGG — G is not a hex digit; h ::= [0-9a-fA-F]
        self.bad(r'<tool>{"tool":"write_file","path":"a.py","content":"bad\uGGGG"}</tool>')

    def test_invalid_escape_char_rejected(self) -> None:
        # \q — q is not in esc ::= ["\\/bfnrt] and is not a unicode escape
        self.bad('<tool>{"tool":"write_file","path":"a.py","content":"bad\\q"}</tool>')

    # ── structural / tag errors ───────────────────────────────────────────────

    def test_missing_close_tag_rejected(self) -> None:
        self.bad('<tool>{"tool":"read_file","path":"x"}')

    def test_no_tags_rejected(self) -> None:
        self.bad('{"tool":"read_file","path":"x"}')

    def test_trailing_comma_in_json_rejected(self) -> None:
        # Grammar has no trailing-comma production; after str ws it expects "}"
        self.bad('<tool>{"tool":"read_file","path":"x",}</tool>')

    def test_extra_field_rejected(self) -> None:
        # Grammar enforces exact key sets — any extra key breaks the strict sequence
        self.bad('<tool>{"tool":"read_file","path":"x","extra":"y"}</tool>')

    # ── valid string edge cases ───────────────────────────────────────────────

    def test_write_file_empty_string_values_valid(self) -> None:
        # chars ::= ch* — zero chars is allowed; empty path is grammatically valid
        self.ok('<tool>{"tool":"write_file","path":"","content":""}</tool>')

    def test_write_file_double_backslash_valid(self) -> None:
        # \\ in JSON → ch ::= "\\" esc, esc includes \\ ; then plain chars follow
        self.ok(r'<tool>{"tool":"write_file","path":"a.py","content":"back\\slash"}</tool>')

    def test_write_file_unicode_escape_in_content_valid(self) -> None:
        # A (6 literal chars in model output) is valid: esc ::= "u" h h h h
        self.ok('<tool>{"tool":"write_file","path":"a.py","content":"\\u0041"}</tool>')


if __name__ == "__main__":
    unittest.main(verbosity=2)
