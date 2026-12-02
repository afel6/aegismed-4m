"""The SQL guard: one tenant-filtered, row-limited SELECT over the four clinical tables.

`guard_sql` refuses every statement but a plain SELECT whose tables, columns, functions and cast types are on
the allow-lists below. It then rewrites each table reference into a subquery filtered on the caller's tenant
and sets the outermost row limit. A refusal is `UnsafeSQLError` with one fixed sentence per rule, never the
statement's text (docs/contracts/api.md maps it to HTTP 422).
"""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.qualify import qualify
from sqlglot.tokens import TokenType

from src.core.constants import SCHEMA_COLUMNS
from src.core.errors import UnsafeSQLError
from src.core.schemas import TenantID

ROW_LIMIT = 100
# Each allowed function and the node it parses into. A schema-qualified call (pg_catalog.lower(x)) parses as
# an unnamed function and is refused.
_FUNCTION_NODES = {
    "count": exp.Count,
    "sum": exp.Sum,
    "avg": exp.Avg,
    "min": exp.Min,
    "max": exp.Max,
    "round": exp.Round,
    "coalesce": exp.Coalesce,
    "date_trunc": exp.TimestampTrunc,
    "extract": exp.Extract,
    "lower": exp.Lower,
    "upper": exp.Upper,
}
ALLOWED_FUNCTIONS = frozenset(_FUNCTION_NODES)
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

_POSTGRES = Dialect.get_or_raise("postgres")

# SQL syntax that sqlglot models as a function: AND, OR, CASE and its WHEN branches, a cast (its type is
# checked on its own) and EXISTS.
_SYNTAX_NODES = (exp.And, exp.Or, exp.Case, exp.If, exp.Cast, exp.Exists)
_CALL_NODES = (*_FUNCTION_NODES.values(), *_SYNTAX_NODES)
_CAST_TYPES = frozenset(exp.DataType.build(name, dialect=_POSTGRES).this for name in ALLOWED_CAST_TYPES)
_SCHEMA = {table: dict.fromkeys(columns, "text") for table, columns in SCHEMA_COLUMNS.items()}

_NOT_ONE_STATEMENT = "The query must be exactly one valid SQL statement."
_NOT_PLAIN_SELECT = "Only a plain SELECT query is allowed."
_TABLE_REFUSED = "The query reads a table that is not allowed."
_COLUMN_REFUSED = "The query names a column that is not allowed."
_FUNCTION_REFUSED = "The query calls a function that is not allowed."
_CAST_REFUSED = "The query casts to a type that is not allowed."
_TOO_DEEP = "The query is nested too deeply to check."


class _Parser(_POSTGRES.parser_class):
    """sqlglot's Postgres parser, with the allowed functions and CAST as the only names it knows how to call.

    sqlglot reads other names as the same nodes (date_part as EXTRACT, ifnull as COALESCE, if as CASE); here
    they stay unknown calls, which are refused.
    """

    FUNCTIONS = {
        name: build
        for name, build in _POSTGRES.parser_class.FUNCTIONS.items()
        if name.lower() in ALLOWED_FUNCTIONS
    }
    FUNCTION_PARSERS = {
        name: parse
        for name, parse in _POSTGRES.parser_class.FUNCTION_PARSERS.items()
        if name.lower() in ALLOWED_FUNCTIONS | {"cast"}
    }
    NO_PAREN_FUNCTION_PARSERS = {
        name: parse
        for name, parse in _POSTGRES.parser_class.NO_PAREN_FUNCTION_PARSERS.items()
        if name in ("ANY", "CASE")
    }


def guard_sql(sql: str, tenant_id: TenantID) -> str:
    """Returns the Postgres text that may run for `tenant_id`, or raises UnsafeSQLError."""
    try:
        return _guarded_text(sql, tenant_id)
    except RecursionError:
        raise UnsafeSQLError(_TOO_DEEP) from None


@contextmanager
def _sqlglot_call() -> Iterator[None]:
    """Turns sqlglot's failure on a statement into a refusal.

    On text it cannot read, sqlglot also raises built-in exceptions (KeyError, TypeError, AssertionError),
    some with the statement in the message. Only its own calls run in here: the guard's errors stay visible.
    """
    try:
        yield
    except (RecursionError, UnsafeSQLError):
        raise
    except Exception:
        raise UnsafeSQLError(_NOT_ONE_STATEMENT) from None


def _guarded_text(sql: str, tenant_id: TenantID) -> str:
    filtered = _filter_tables(_checked_select(sql), tenant_id)
    limit = _row_limit(filtered)
    # Every identifier goes out quoted, so a name sqlglot read as a column (user, current_role) can never run
    # as one of Postgres's keyword functions; comments are left out of the text that runs.
    limited = filtered.limit(limit)
    with _sqlglot_call():
        text = limited.sql(dialect=_POSTGRES, identify=True, comments=False)
    # The text is what runs, so it is read and checked again: sqlglot writes some calls under another name
    # (max(a, b) goes out as GREATEST) and some parts of a statement as plain text.
    _check_rewrite(_checked_select(text), tenant_id, limit)
    return text


def _checked_select(sql: str) -> exp.Select:
    tree = _parse_one_select(sql)
    _check_plain_select(tree)
    _check_tables(tree)
    _check_functions(tree)
    _check_casts(tree)
    _check_raw_text(tree)
    _check_columns(tree)
    return tree


def _check_rewrite(written: exp.Select, tenant_id: TenantID, limit: int) -> None:
    """Every table is read through its tenant filter, the row limit is set and every identifier is quoted."""
    filtered = all(
        table.parent_select == _tenant_select(table, tenant_id) for table in written.find_all(exp.Table)
    )
    limited = written.args.get("limit") == exp.Limit(expression=exp.Literal.number(limit))
    quoted = all(identifier.quoted for identifier in written.find_all(exp.Identifier))
    if not (filtered and limited and quoted):
        raise UnsafeSQLError(_NOT_ONE_STATEMENT)


def _parse_one_select(sql: str) -> exp.Select:
    """One statement, at most one `;` and only at its end, starting with SELECT; unquoted names folded."""
    try:
        tokens = _POSTGRES.tokenize(sql)
    except SqlglotError:
        raise UnsafeSQLError(_NOT_ONE_STATEMENT) from None
    semicolons = [i for i, token in enumerate(tokens) if token.token_type == TokenType.SEMICOLON]
    if not tokens or semicolons not in ([], [len(tokens) - 1]):
        raise UnsafeSQLError(_NOT_ONE_STATEMENT)
    # Checked before parsing: sqlglot logs the text of a statement it can only keep as a raw command.
    if tokens[0].token_type != TokenType.SELECT:
        raise UnsafeSQLError(_NOT_PLAIN_SELECT)
    with _sqlglot_call():
        parsed = _Parser(dialect=_POSTGRES).parse(tokens, sql)
    statements = [node for node in parsed if not isinstance(node, exp.Semicolon)]  # a comment after the `;`
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise UnsafeSQLError(_NOT_PLAIN_SELECT)
    return normalize_identifiers(statements[0], dialect=_POSTGRES)


def _check_plain_select(tree: exp.Select) -> None:
    """WITH, UNION / INTERSECT / EXCEPT, SELECT INTO and locking clauses are refused at any depth."""
    if tree.find(exp.With, exp.SetOperation, exp.Into, exp.Lock):
        raise UnsafeSQLError(_NOT_PLAIN_SELECT)


def _check_tables(tree: exp.Select) -> None:
    """Every table is one of SCHEMA_COLUMNS's tables, named without a schema."""
    for table in tree.find_all(exp.Table):
        plain_name = isinstance(table.this, exp.Identifier) and not table.db and not table.catalog
        if not plain_name or table.name not in SCHEMA_COLUMNS:
            raise UnsafeSQLError(_TABLE_REFUSED)


def _check_functions(tree: exp.Select) -> None:
    for node in tree.find_all(exp.Func):
        if not isinstance(node, _CALL_NODES):
            raise UnsafeSQLError(_FUNCTION_REFUSED)


def _check_casts(tree: exp.Select) -> None:
    """Every type named in a cast or a typed literal is allowed; an INTERVAL literal is a cast to interval."""
    for node in tree.find_all(exp.DataType, exp.Interval):
        if isinstance(node, exp.Interval) or node.this not in _CAST_TYPES:
            raise UnsafeSQLError(_CAST_REFUSED)


def _check_raw_text(tree: exp.Select) -> None:
    """Refuses the parts sqlglot writes out without quotes, unless they are a bare word or a whole number.

    An OPERATOR(...) may name any operator and is refused whole. A UESCAPE clause is refused as well: sqlglot
    builds a pattern from its text and can fail on it.
    """
    if tree.find(exp.Operator):
        raise UnsafeSQLError(_FUNCTION_REFUSED)
    if tree.find(exp.Placeholder) or any(
        text.args.get("escape") for text in tree.find_all(exp.UnicodeString)
    ):
        raise UnsafeSQLError(_NOT_ONE_STATEMENT)
    for extract in tree.find_all(exp.Extract):
        if not isinstance(extract.this, (exp.Var, exp.Literal)) or not extract.name.isidentifier():
            raise UnsafeSQLError(_FUNCTION_REFUSED)
    for param in tree.find_all(exp.DataTypeParam):
        if param.args.get("expression") or not param.this.is_int:
            raise UnsafeSQLError(_CAST_REFUSED)


def _check_columns(tree: exp.Select) -> None:
    """Every column is a SCHEMA_COLUMNS column of a table in scope, a subquery column or an output alias.

    A field of a row, as in (p).full_name, is refused: Postgres also reads that form as a function call.
    """
    if tree.find(exp.Dot):
        raise UnsafeSQLError(_COLUMN_REFUSED)
    with _sqlglot_call():
        try:
            qualified = qualify(tree.copy(), schema=_SCHEMA, dialect=_POSTGRES, validate_qualify_columns=True)
        except SqlglotError:
            raise UnsafeSQLError(_COLUMN_REFUSED) from None
    # qualify leaves a name it cannot resolve unqualified (as inside an aggregate in HAVING): only an output
    # alias of its own SELECT may stay that way.
    for column in qualified.find_all(exp.Column):
        select = column.parent_select
        aliases = {projection.alias_or_name for projection in select.expressions} if select else set()
        if not column.table and column.name not in aliases:
            raise UnsafeSQLError(_COLUMN_REFUSED)


def _filter_tables(tree: exp.Select, tenant_id: TenantID) -> exp.Select:
    filtered = tree.copy()
    for table in list(filtered.find_all(exp.Table)):
        table.replace(_tenant_rows(table, tenant_id))
    return filtered


def _tenant_rows(table: exp.Table, tenant_id: TenantID) -> exp.Subquery:
    """`(SELECT * FROM <table> WHERE tenant_id = '<tenant_id>') AS <alias or table name>`.

    The joins of a parenthesized join hang on its first table and move to the subquery; their tables are
    rewritten in turn.
    """
    alias = table.args.get("alias") or exp.TableAlias(this=exp.to_identifier(table.name))
    return exp.Subquery(this=_tenant_select(table, tenant_id), alias=alias, joins=table.args.get("joins"))


def _tenant_select(table: exp.Table, tenant_id: TenantID) -> exp.Select:
    return (
        exp.select("*")
        .from_(exp.Table(this=exp.to_identifier(table.name, quoted=True)))
        .where(exp.column("tenant_id", quoted=True).eq(exp.Literal.string(tenant_id)))
    )


def _row_limit(select: exp.Select) -> int:
    """The statement's own outermost limit when it is a plain integer up to ROW_LIMIT, else ROW_LIMIT."""
    clause = select.args.get("limit")
    if isinstance(clause, exp.Fetch):
        count = clause.args.get("count") or exp.Literal.number(1)  # FETCH FIRST ROW ONLY is one row
    elif isinstance(clause, exp.Limit):
        count = clause.expression
    else:
        return ROW_LIMIT
    if isinstance(count, exp.Literal) and count.is_int and int(count.name) <= ROW_LIMIT:
        return int(count.name)
    return ROW_LIMIT
