"""sqlglot's Postgres parser, held to the function names the SQL guard allows."""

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

POSTGRES = Dialect.get_or_raise("postgres")

NOT_PLAIN_SELECT = "Only a plain SELECT query is allowed."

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

    def _parse_types(self, check_func: bool = False, **options: bool) -> exp.Expr | None:
        is_call = check_func and self._next.token_type == TokenType.L_PAREN
        if is_call and self._curr.token_type not in _TYPE_TOKENS:
            return None
        return super()._parse_types(check_func=check_func, **options)
