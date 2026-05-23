"""Offline tests for grammar/functiongemma.gbnf.

Validates the FunctionGemma native function-call format:

    <start_function_call>call:FUNC_NAME{KEY:<escape>VALUE<escape>[, ...]}<end_function_call>

Uses the same pure-Python NFA-based GBNFMatcher as test_grammar.py —
no llama.cpp or model required.
"""

import os
import sys
import unittest

# Allow importing from the same directory.
sys.path.insert(0, os.path.dirname(__file__))

from test_grammar import GBNFMatcher, parse_gbnf  # noqa: E402

_GRAMMAR_FILE = os.path.join(os.path.dirname(__file__), "functiongemma.gbnf")


class FunctionGemmaGrammarTest(unittest.TestCase):
    """Tests for the FunctionGemma native function-call grammar."""

    @classmethod
    def setUpClass(cls) -> None:
        with open(_GRAMMAR_FILE, encoding="utf-8") as fh:
            rules = parse_gbnf(fh.read())
        cls.m = GBNFMatcher(rules)

    def ok(self, s: str) -> None:
        self.assertTrue(self.m.matches(s), f"expected MATCH for: {s!r}")

    def bad(self, s: str) -> None:
        self.assertFalse(self.m.matches(s), f"expected REJECT for: {s!r}")

    # ── valid function calls ──────────────────────────────────────────────────

    def test_no_args(self) -> None:
        """Function call with empty argument list."""
        self.ok("<start_function_call>call:get_time{}<end_function_call>")

    def test_single_arg(self) -> None:
        """Function call with one argument."""
        self.ok(
            "<start_function_call>"
            "call:get_weather{location:<escape>London<escape>}"
            "<end_function_call>"
        )

    def test_two_args(self) -> None:
        """Function call with two arguments."""
        self.ok(
            "<start_function_call>"
            "call:get_weather{location:<escape>London<escape>, unit:<escape>celsius<escape>}"
            "<end_function_call>"
        )

    def test_three_args(self) -> None:
        """Function call with three arguments."""
        self.ok(
            "<start_function_call>"
            "call:search{query:<escape>python list<escape>, page:<escape>1<escape>, limit:<escape>10<escape>}"
            "<end_function_call>"
        )

    def test_underscore_in_func_name(self) -> None:
        """Function names may contain underscores."""
        self.ok(
            "<start_function_call>"
            "call:write_file{path:<escape>/workspace/hello.py<escape>}"
            "<end_function_call>"
        )

    def test_underscore_in_param_name(self) -> None:
        """Parameter names may contain underscores."""
        self.ok(
            "<start_function_call>"
            "call:run_cmd{command:<escape>ls -la<escape>, work_dir:<escape>/tmp<escape>}"
            "<end_function_call>"
        )

    def test_numeric_chars_in_name(self) -> None:
        """Function and param names may contain digits (not as first char)."""
        self.ok(
            "<start_function_call>"
            "call:tool2{arg1:<escape>value<escape>}"
            "<end_function_call>"
        )

    def test_empty_value(self) -> None:
        """Empty values are allowed — <escape><escape> is valid."""
        self.ok(
            "<start_function_call>"
            "call:foo{key:<escape><escape>}"
            "<end_function_call>"
        )

    def test_value_with_spaces(self) -> None:
        """Values may contain spaces."""
        self.ok(
            "<start_function_call>"
            "call:say{message:<escape>hello world<escape>}"
            "<end_function_call>"
        )

    def test_value_with_special_chars(self) -> None:
        """Values may contain most special characters (excluding <)."""
        self.ok(
            "<start_function_call>"
            "call:query{sql:<escape>SELECT * FROM users WHERE id > 0;<escape>}"
            "<end_function_call>"
        )

    def test_no_space_between_args(self) -> None:
        """Comma with no trailing space is valid."""
        self.ok(
            "<start_function_call>"
            "call:foo{a:<escape>1<escape>,b:<escape>2<escape>}"
            "<end_function_call>"
        )

    # ── rejection cases ───────────────────────────────────────────────────────

    def test_empty_string_rejected(self) -> None:
        self.bad("")

    def test_free_text_rejected(self) -> None:
        self.bad("Hello, how can I help?")

    def test_missing_start_tag_rejected(self) -> None:
        """Missing <start_function_call> makes the whole string invalid."""
        self.bad("call:foo{}<end_function_call>")

    def test_missing_end_tag_rejected(self) -> None:
        """Truncated output without closing tag is rejected."""
        self.bad("<start_function_call>call:foo{}")

    def test_wrong_keyword_rejected(self) -> None:
        """'invoke' is not a valid keyword — must be 'call:'."""
        self.bad("<start_function_call>invoke:foo{}<end_function_call>")

    def test_value_with_lt_rejected(self) -> None:
        """Values containing < ambiguate the <escape> delimiter and are rejected.

        This is the key limitation of FunctionGemma's native format: it cannot
        carry values that include < characters (e.g. HTML, XML, or file content
        containing angle brackets).  Use tools.gbnf for those cases.
        """
        self.bad(
            "<start_function_call>"
            "call:foo{html:<escape>a<b><escape>}"
            "<end_function_call>"
        )

    def test_digit_first_func_name_rejected(self) -> None:
        """Function names must not start with a digit."""
        self.bad("<start_function_call>call:2bad{}<end_function_call>")

    def test_json_tool_format_rejected(self) -> None:
        """Our JSON <tool> format is not accepted by this grammar."""
        self.bad('<tool>{"tool":"write_file","path":"x.py","content":"hi"}</tool>')

    def test_response_tag_rejected(self) -> None:
        """<response> blocks are not accepted by this grammar."""
        self.bad("<response>Done.</response>")

    # ── function/parameter name edge cases ────────────────────────────────────

    def test_dash_in_func_name_rejected(self) -> None:
        """Dash is not in func-name-rest ([a-zA-Z0-9_]) — hyphenated names fail."""
        self.bad("<start_function_call>call:my-func{}<end_function_call>")

    def test_dot_in_func_name_rejected(self) -> None:
        """Dot is not in func-name-rest — dotted names fail."""
        self.bad("<start_function_call>call:my.func{}<end_function_call>")

    def test_space_in_func_name_rejected(self) -> None:
        """Space is not in func-name-rest — names with spaces fail."""
        self.bad("<start_function_call>call:my func{}<end_function_call>")

    def test_digit_first_param_name_rejected(self) -> None:
        """Parameter names follow func-name; first char must be [a-zA-Z_]."""
        self.bad(
            "<start_function_call>"
            "call:foo{1arg:<escape>val<escape>}"
            "<end_function_call>"
        )

    # ── argument-list comma errors ────────────────────────────────────────────

    def test_trailing_comma_rejected(self) -> None:
        """args requires an arg after each comma — trailing comma has no following arg."""
        self.bad(
            "<start_function_call>"
            "call:foo{a:<escape>val<escape>,}"
            "<end_function_call>"
        )

    def test_leading_comma_rejected(self) -> None:
        """A leading comma before any arg is not in the grammar."""
        self.bad(
            "<start_function_call>"
            "call:foo{,a:<escape>val<escape>}"
            "<end_function_call>"
        )

    def test_double_comma_rejected(self) -> None:
        """Double comma between args is not allowed."""
        self.bad(
            "<start_function_call>"
            "call:foo{a:<escape>1<escape>,,b:<escape>2<escape>}"
            "<end_function_call>"
        )

    # ── structural errors ─────────────────────────────────────────────────────

    def test_missing_braces_rejected(self) -> None:
        """Function call must have { } — omitting them is not valid."""
        self.bad("<start_function_call>call:foo<end_function_call>")

    def test_extra_content_after_end_tag_rejected(self) -> None:
        """Trailing text after <end_function_call> is not consumed by root."""
        self.bad("<start_function_call>call:foo{}<end_function_call>extra")

    def test_incomplete_escape_delimiter_rejected(self) -> None:
        """Value with opening <escape> but no closing <escape> is invalid."""
        self.bad(
            "<start_function_call>"
            "call:foo{a:<escape>val}"
            "<end_function_call>"
        )

    # ── valid cases covering untested value content ───────────────────────────

    def test_colon_in_value_valid(self) -> None:
        """Colons are allowed in values — escape-value ::= [^<]* permits them."""
        self.ok(
            "<start_function_call>"
            "call:foo{url:<escape>http://localhost:8080<escape>}"
            "<end_function_call>"
        )

    def test_braces_in_value_valid(self) -> None:
        """Curly braces are allowed in values — only < is excluded."""
        self.ok(
            "<start_function_call>"
            "call:foo{data:<escape>{\"key\":\"val\"}<escape>}"
            "<end_function_call>"
        )

    def test_four_args_valid(self) -> None:
        """Four arguments — exercises the repetition in args ::= (arg ("," " "? arg)*)."""
        self.ok(
            "<start_function_call>"
            "call:search{"
            "q:<escape>python<escape>, "
            "page:<escape>2<escape>, "
            "limit:<escape>20<escape>, "
            "sort:<escape>date<escape>"
            "}"
            "<end_function_call>"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
