"""What the SQL guard allows, and sqlglot's Postgres parser held to the allowed function and type names."""

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.tokens import Token, TokenType

from src.core.errors import UnsafeSQLError

ALLOWED_FUNCTIONS = frozenset(
    ("count", "sum", "avg", "min", "max", "round", "coalesce", "date_trunc", "extract", "lower", "upper")
)
ALLOWED_CAST_TYPES = frozenset(
    {
        "integer",
        "bigint",
        "numeric",
        "real",
        "double precision",
        "text",
        "varchar",
        "date",
        "timestamp",
        "boolean",
    }
)

# The syntax a statement may use: each node class it may be read into, with the only arguments that node may
# carry. Whatever else sqlglot can read is refused.
NODE_ARGS = {
    # Clauses
    exp.Select: "expressions distinct from_ joins where group having windows order limit offset",
    exp.Distinct: "expressions on",
    **dict.fromkeys((exp.From, exp.TableAlias, exp.Where, exp.Having), "this"),
    exp.Join: "this on using side kind method",
    exp.Table: "this alias joins",
    exp.Subquery: "this alias joins",
    exp.Group: "expressions",
    exp.Order: "expressions",
    exp.Ordered: "this desc nulls_first",
    exp.Limit: "expression",
    exp.Offset: "expression",
    exp.Fetch: "direction count limit_options",
    exp.LimitOptions: "rows with_ties",
    # Names and values
    exp.Alias: "this alias",
    exp.Column: "this table",
    exp.Identifier: "this quoted",
    exp.Literal: "this is_string",
    **dict.fromkeys((exp.RawString, exp.UnicodeString, exp.Boolean, exp.Var), "this"),
    **dict.fromkeys((exp.Star, exp.Null), ""),
    # Operators and other expressions
    **dict.fromkeys((exp.And, exp.Or, exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE), "this expression"),
    **dict.fromkeys((exp.NullSafeEQ, exp.NullSafeNEQ, exp.Escape), "this expression"),
    **dict.fromkeys((exp.Add, exp.Sub, exp.Mul, exp.Mod), "this expression"),
    **dict.fromkeys((exp.Not, exp.Neg, exp.Paren, exp.Exists, exp.Any, exp.All), "this"),
    **dict.fromkeys((exp.Like, exp.ILike, exp.Is), "this expression negate"),
    exp.Div: "this expression typed",
    exp.DPipe: "this expression safe",
    exp.Between: "this low high",
    exp.In: "this expressions query",
    exp.Tuple: "expressions",
    exp.Case: "this ifs default",
    exp.If: "this true",
    exp.Cast: "this to",
    exp.DataType: "this expressions",
    exp.DataTypeParam: "this",
    # Allowed functions and the window they may run over
    **dict.fromkeys((exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Lower, exp.Upper), "this"),
    exp.Count: "this big_int",
    exp.Round: "this decimals",
    exp.Coalesce: "this expressions",
    exp.TimestampTrunc: "this unit zone",
    exp.Extract: "this expression",
    exp.Filter: "this expression",
    exp.Window: "this partition_by order spec over alias",
    exp.WindowSpec: "kind start start_side end end_side",
}
ALLOWED_NODES = frozenset(NODE_ARGS)
# The words sqlglot keeps as plain text in a join, a window or a FETCH.
_KEYWORDS = frozenset(
    "INNER OUTER CROSS LEFT RIGHT FULL NATURAL OVER ROWS RANGE GROUPS UNBOUNDED PRECEDING FOLLOWING"
    " FIRST NEXT".split()
) | {"CURRENT ROW"}
_MAX_NAME_BYTES = 63
_MAX_NUMBER_TEXT_CHARS = 30

# The names Postgres itself has for the allowed types.
_TYPE_NAMES = ALLOWED_CAST_TYPES | {
    "int",
    "int4",
    "int8",
    "bool",
    "decimal",
    "dec",
    "float",
    "float4",
    "float8",
    "character varying",
    "char varying",
    "timestamp without time zone",
}

POSTGRES = Dialect.get_or_raise("postgres")

NOT_ONE_STATEMENT = "The query must be exactly one valid SQL statement."
SYNTAX_REFUSED = "The query uses SQL syntax that is not allowed."
FUNCTION_REFUSED = "The query calls a function that is not allowed."
NOT_PLAIN_SELECT = "Only a plain SELECT query is allowed."
NUMBER_REFUSED = "The query has a number that is too long or in exponent form."

_TYPE_SIZE = re.compile(r" \([^)]*\)")
_TYPE_TOKENS = frozenset(POSTGRES.tokenize(name)[0].token_type for name in ALLOWED_CAST_TYPES)

# In the text of a number: an exponent, or the escape of a U& string, which may spell one.
_EXPONENT = re.compile(r"[0-9]\.?e[+-]?[0-9]|\\", re.IGNORECASE)
_NUMBER_TYPES = frozenset(
    exp.DataType.build(name, dialect=POSTGRES).this
    for name in ("integer", "bigint", "numeric", "real", "double precision")
)
_NUMBER_COLUMN = "value"  # the only one in src/data/schema.sql
_NUMBERS = (exp.Mul, exp.Div, exp.Mod, exp.Count, exp.Sum, exp.Avg, exp.Round, exp.Extract)
_TWO_VALUES = (
    *(exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod),
    *(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NullSafeEQ, exp.NullSafeNEQ),
)


def _is_expected(node: exp.Expr, value: object) -> bool:
    """Whether `value` may stand in `node`: free text only in a name or a literal, else a known keyword."""
    if isinstance(value, bool):
        return True
    if isinstance(node, exp.Identifier):  # Postgres cuts a longer name, and two may become one
        return isinstance(value, str) and len(value.encode(errors="surrogatepass")) <= _MAX_NAME_BYTES
    if isinstance(node, (exp.Literal, exp.RawString, exp.UnicodeString)):
        return isinstance(value, str)
    if isinstance(node, exp.Var):  # a date part, or ALL in LIMIT ALL
        in_place = isinstance(node.parent, (exp.Extract, exp.TimestampTrunc, exp.Limit))
        return in_place and isinstance(value, str) and value.isidentifier()
    return isinstance(value, (exp.Expr, exp.DType)) or (isinstance(value, str) and value.upper() in _KEYWORDS)


def check_syntax(tree: exp.Select) -> None:
    """Every node is of an allowed class and carries only the arguments and values that class may have.

    The left side of BETWEEN and IN holds no other BETWEEN or IN, and text that stands for a number is short.
    """
    for node in tree.walk():
        if type(node) not in ALLOWED_NODES:
            raise UnsafeSQLError(SYNTAX_REFUSED)
        for key, value in node.args.items():
            if value is None or value is False or value == []:
                continue
            values = value if isinstance(value, list) else [value]
            if key not in NODE_ARGS[type(node)].split() or not all(_is_expected(node, v) for v in values):
                raise UnsafeSQLError(SYNTAX_REFUSED)
    # Postgres writes the left side out again for each value, so nested ones would multiply.
    if any(node.this.find(exp.Between, exp.In) for node in tree.find_all(exp.Between, exp.In)):
        raise UnsafeSQLError(SYNTAX_REFUSED)
    if any(map(_has_large_number_text, tree.walk())):
        raise UnsafeSQLError(NUMBER_REFUSED)


def _has_large_number_text(node: exp.Expr) -> bool:
    """Whether `node` makes a number of a text that is too long or in exponent form."""
    if isinstance(node, exp.Cast):
        text = _inside(node.this, exp.Paren, exp.Cast)
        return node.to.this in _NUMBER_TYPES and not text.is_number and _is_large(_text(text))
    return any(map(_mix_large_text, _values_of_one_type(node)))


def _inside(node: exp.Expr, *around: type[exp.Expr]) -> exp.Expr:
    while isinstance(node, around):
        node = node.this
    return node


def _is_large(text: str) -> bool:
    return len(text) > _MAX_NUMBER_TEXT_CHARS or _EXPONENT.search(text) is not None


def _is_string(node: exp.Expr) -> bool:
    return node.is_string or isinstance(node, (exp.RawString, exp.UnicodeString))


def _text(node: exp.Expr) -> str:
    """The text of a literal or of parts joined by ||, with a digit for each part that is not a literal."""
    node = _inside(node, exp.Paren, exp.Cast)
    if isinstance(node, exp.DPipe):
        return "".join(map(_text, node.flatten()))
    return node.name if node.is_number or _is_string(node) else "0"


def _values_of_one_type(node: exp.Expr) -> list[list[exp.Expr]]:
    """The values `node` compares or calculates with: Postgres reads a string literal as the others' type."""
    if isinstance(node, _TWO_VALUES):
        return [[node.this, node.expression]]
    if isinstance(node, exp.In):
        return [[node.this, *node.expressions]]
    if isinstance(node, exp.Between):
        return [[node.this, node.args["low"]], [node.this, node.args["high"]]]
    if isinstance(node, exp.Case) and node.this:
        return [[node.this, branch.this] for branch in node.args["ifs"]]
    return []


def _mix_large_text(values: Iterable[exp.Expr]) -> bool:
    """Whether a number stands beside a string literal that is too long or in exponent form."""
    values = [_inside(value, exp.Paren, exp.Any) for value in values]
    if all(isinstance(value, exp.Tuple) for value in values):
        return any(map(_mix_large_text, zip(*(value.expressions for value in values), strict=False)))
    large = any(_is_string(value) and _is_large(value.name) for value in values)
    return large and any(map(_is_number, values))


def _is_number(node: exp.Expr) -> bool:
    """Whether `node` is seen to be a number where it stands; a column of a subquery is not."""
    node = _inside(node, exp.Paren, exp.Neg, exp.Min, exp.Max, exp.Coalesce, exp.Filter, exp.Window)
    if isinstance(node, (exp.Add, exp.Sub)):  # with a date, the result is no number
        return all(_is_number(value) or _is_string(value) for value in (node.this, node.expression))
    if isinstance(node, exp.Cast):
        return node.to.this in _NUMBER_TYPES
    if isinstance(node, exp.Column):
        return node.name == _NUMBER_COLUMN
    return node.is_number or isinstance(node, _NUMBERS)


class SelectParser(POSTGRES.parser_class):
    """sqlglot's Postgres parser, with the allowed functions and CAST as the only names it knows how to call.

    sqlglot reads other names as the same nodes (date_part as EXTRACT, ifnull as COALESCE, if as CASE); here
    they stay unknown calls, which are refused.
    """

    FUNCTIONS = {
        name: build
        for name, build in POSTGRES.parser_class.FUNCTIONS.items()
        if name.lower() in ALLOWED_FUNCTIONS
    }
    FUNCTION_PARSERS = {
        name: parse
        for name, parse in POSTGRES.parser_class.FUNCTION_PARSERS.items()
        if name.lower() in ALLOWED_FUNCTIONS | {"cast"}
    }
    NO_PAREN_FUNCTION_PARSERS = {
        name: parse
        for name, parse in POSTGRES.parser_class.NO_PAREN_FUNCTION_PARSERS.items()
        if name in ("ANY", "CASE")
    }

    def _warn_unsupported(self) -> None:
        """sqlglot calls this to log the text of a statement it can only keep as a raw command."""
        raise UnsafeSQLError(NOT_PLAIN_SELECT)

    def _parse_function_call(self, *args, **options) -> exp.Expr | None:
        """Postgres folds only ASCII letters, and none inside quotes: "SUM" is not sum."""
        name = self._curr.text
        quoted = self._curr.token_type == TokenType.IDENTIFIER
        other_name = not name.isascii() or (quoted and name != name.lower())
        if other_name and self._next.token_type == TokenType.L_PAREN:
            raise UnsafeSQLError(FUNCTION_REFUSED)
        return super()._parse_function_call(*args, **options)

    def reset(self) -> None:
        super().reset()
        self._joins = {}

    def _parse_join(
        self, skip_join_token: bool = False, parse_bracket: bool = False, alias_tokens=None
    ) -> exp.Join | None:
        """Reads each join once: after a JOIN without a condition sqlglot reads the next ones twice."""
        key = (self._index, skip_join_token, parse_bracket, frozenset(alias_tokens or ()))
        if key not in self._joins:
            join = super()._parse_join(skip_join_token, parse_bracket, alias_tokens)
            self._joins[key] = (join and join.copy(), self._index)
            return join
        join, end = self._joins[key]
        self._retreat(end)
        return join and join.copy()

    def _can_parse_limit_or_offset(self) -> bool:
        """Postgres has no name LIMIT or OFFSET; sqlglot would read the clause to see, and then again."""
        return bool(self._match_set(self.AMBIGUOUS_ALIAS_TOKENS, advance=False))

    # At the start of an expression sqlglot reads a type name with its brackets as a type first and then again
    # as a call or a comparison. Only numbers may stand in them the first time: with types or expressions in
    # them, the time doubles at each nesting level, which is seconds within the guard's limits.
    NESTED_TYPE_TOKENS = frozenset()

    def _parse_type_size(self) -> exp.DataTypeParam | None:
        if not self._match(TokenType.NUMBER):
            return None
        return self.expression(exp.DataTypeParam(this=exp.Literal.number(self._prev.text)))

    def _parse_types(
        self, check_func: bool = False, allow_identifiers: bool = True, **options: bool
    ) -> exp.Expr | None:
        """Gives a type that is not written as one of _TYPE_NAMES as the unknown type, which is refused.

        sqlglot reads type names of other databases and quoted names as Postgres types. Nothing is raised
        here: sqlglot also looks for a type where a column may stand, and a column may be called number.
        """
        start = self._index
        is_call = check_func and self._next.token_type == TokenType.L_PAREN
        if is_call and self._curr.token_type not in _TYPE_TOKENS:
            return None
        if allow_identifiers and self._match(TokenType.IDENTIFIER):
            return exp.DataType(this=exp.DType.UNKNOWN)
        parsed = super()._parse_types(check_func=check_func, allow_identifiers=allow_identifiers, **options)
        if check_func and self._curr.token_type != TokenType.STRING:
            self._retreat(start)  # a column or a call: only a string makes a type name a typed literal
            return None
        written = " ".join(token.text.lower() for token in self._tokens[start : self._index])
        if isinstance(parsed, exp.DataType) and _TYPE_SIZE.sub("", written) not in _TYPE_NAMES:
            return exp.DataType(this=exp.DType.UNKNOWN)
        return parsed


@contextmanager
def sqlglot_call(sentence: str = NOT_ONE_STATEMENT) -> Iterator[None]:
    """Turns sqlglot's failure on a statement into a refusal, with `sentence` for an error of its own.

    On text it cannot read, sqlglot also raises built-in exceptions (KeyError, TypeError, AssertionError),
    some with the statement in the message. Only its own calls run in here: the guard's errors stay visible.
    """
    try:
        yield
    except (RecursionError, UnsafeSQLError):
        raise
    except SqlglotError:
        raise UnsafeSQLError(sentence) from None
    except Exception:
        raise UnsafeSQLError(NOT_ONE_STATEMENT) from None


def tokenize(sql: str) -> list[Token]:
    try:
        return POSTGRES.tokenize(sql)
    except SqlglotError:
        raise UnsafeSQLError(NOT_ONE_STATEMENT) from None


def parse_one_select(sql: str, tokens: list[Token]) -> exp.Select:
    """One statement, at most one `;` and only at its end, starting with SELECT; unquoted names folded."""
    semicolons = [i for i, token in enumerate(tokens) if token.token_type == TokenType.SEMICOLON]
    if not tokens or semicolons not in ([], [len(tokens) - 1]):
        raise UnsafeSQLError(NOT_ONE_STATEMENT)
    # No allowed syntax uses [, and sqlglot reads what follows it several times at each nesting level.
    if any(token.token_type == TokenType.L_BRACKET for token in tokens):
        raise UnsafeSQLError(SYNTAX_REFUSED)
    if tokens[0].token_type != TokenType.SELECT:
        raise UnsafeSQLError(NOT_PLAIN_SELECT)
    with sqlglot_call():
        parsed = SelectParser(dialect=POSTGRES).parse(tokens, sql)
    statements = [node for node in parsed if not isinstance(node, exp.Semicolon)]  # a comment after the `;`
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise UnsafeSQLError(NOT_PLAIN_SELECT)
    return normalize_identifiers(statements[0], dialect=POSTGRES)


def check_sendable(text: str) -> None:
    """Postgres takes UTF-8 text and reads it up to the first NUL."""
    try:
        text.encode()
    except UnicodeEncodeError:
        raise UnsafeSQLError(NOT_ONE_STATEMENT) from None
    if "\0" in text:
        raise UnsafeSQLError(NOT_ONE_STATEMENT)
