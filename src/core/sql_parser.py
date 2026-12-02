"""sqlglot's Postgres parser, held to the function and type names the SQL guard allows."""

import re

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.tokens import TokenType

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

NOT_PLAIN_SELECT = "Only a plain SELECT query is allowed."

_TYPE_SIZE = re.compile(r" \([^)]*\)")
_TYPE_TOKENS = frozenset(POSTGRES.tokenize(name)[0].token_type for name in ALLOWED_CAST_TYPES)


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

    # At the start of an expression sqlglot reads a type name with its parentheses as a type first and then
    # again as a call. Only numbers may stand there the first time: with types or expressions in them, the
    # time doubles at each nesting level.
    STRUCT_TYPE_TOKENS = ENUM_TYPE_TOKENS = NESTED_TYPE_TOKENS = frozenset()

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
        written = " ".join(token.text.lower() for token in self._tokens[start : self._index])
        if isinstance(parsed, exp.DataType) and _TYPE_SIZE.sub("", written) not in _TYPE_NAMES:
            return exp.DataType(this=exp.DType.UNKNOWN)
        return parsed
