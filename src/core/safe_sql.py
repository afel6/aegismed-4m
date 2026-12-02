"""The SQL guard: one tenant-filtered, row-limited SELECT over the four clinical tables.

`guard_sql` refuses every statement but a plain SELECT whose tables, columns, functions, cast types and syntax
are on the allow-lists below. It then rewrites each table reference into a subquery filtered on the caller's
tenant and sets the outermost row limit. A refusal is `UnsafeSQLError` with one fixed sentence per rule, never
the statement's text (docs/contracts/api.md maps it to HTTP 422).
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

_POSTGRES = Dialect.get_or_raise("postgres")

# The syntax a statement may use: each node class it may be read into, with the only arguments that node may
# carry. Whatever else sqlglot can read is refused.
_NODE_ARGS = {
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
ALLOWED_NODES = frozenset(_NODE_ARGS)
# The words sqlglot keeps as plain text in a join, a window or a FETCH.
_KEYWORDS = frozenset(
    "INNER OUTER CROSS LEFT RIGHT FULL NATURAL OVER ROWS RANGE GROUPS UNBOUNDED PRECEDING FOLLOWING"
    " FIRST NEXT".split()
) | {"CURRENT ROW"}
_MAX_NAME_BYTES = 63

_CAST_TYPES = frozenset(exp.DataType.build(name, dialect=_POSTGRES).this for name in ALLOWED_CAST_TYPES)
_TABLE_COLUMNS = frozenset().union(*SCHEMA_COLUMNS.values())
_SCHEMA = {table: dict.fromkeys(columns, "text") for table, columns in SCHEMA_COLUMNS.items()}

_NOT_ONE_STATEMENT = "The query must be exactly one valid SQL statement."
_NOT_PLAIN_SELECT = "Only a plain SELECT query is allowed."
_TABLE_REFUSED = "The query reads a table that is not allowed."
_COLUMN_REFUSED = "The query names a column that is not allowed."
_FUNCTION_REFUSED = "The query calls a function that is not allowed."
_CAST_REFUSED = "The query casts to a type that is not allowed."
_SYNTAX_REFUSED = "The query uses SQL syntax that is not allowed."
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
    # The guard writes the outermost row limit itself, so any form of it (LIMIT $1) is fine there.
    _check_syntax(tree.limit(ROW_LIMIT))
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
        if type(node) not in ALLOWED_NODES:
            raise UnsafeSQLError(_FUNCTION_REFUSED)


def _check_casts(tree: exp.Select) -> None:
    """Every type named in a cast or a typed literal is allowed; an INTERVAL literal is a cast to interval."""
    for node in tree.find_all(exp.DataType, exp.Interval):
        if isinstance(node, exp.Interval) or node.this not in _CAST_TYPES:
            raise UnsafeSQLError(_CAST_REFUSED)


def _check_syntax(tree: exp.Select) -> None:
    """Every node is of an allowed class and carries only the arguments and values that class may have."""
    for node in tree.walk():
        if type(node) not in ALLOWED_NODES:
            raise UnsafeSQLError(_SYNTAX_REFUSED)
        for key, value in node.args.items():
            if value is None or value is False or value == []:
                continue
            values = value if isinstance(value, list) else [value]
            if key not in _NODE_ARGS[type(node)].split() or not all(_is_expected(node, v) for v in values):
                raise UnsafeSQLError(_SYNTAX_REFUSED)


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


def _check_raw_text(tree: exp.Select) -> None:
    """Refuses an EXTRACT part that is not one bare word and a type parameter that is not a whole number.

    sqlglot writes both out without quotes.
    """
    for extract in tree.find_all(exp.Extract):
        if not extract.name.isidentifier():
            raise UnsafeSQLError(_FUNCTION_REFUSED)
    for param in tree.find_all(exp.DataTypeParam):
        if not param.this.is_int:
            raise UnsafeSQLError(_CAST_REFUSED)


def _check_columns(tree: exp.Select) -> None:
    """Every column is a SCHEMA_COLUMNS column of a table in scope, a subquery column or an output alias."""
    _check_derived_tables(tree)
    with _sqlglot_call():
        try:
            qualified = qualify(tree.copy(), schema=_SCHEMA, dialect=_POSTGRES, validate_qualify_columns=True)
        except SqlglotError:
            raise UnsafeSQLError(_COLUMN_REFUSED) from None
    if qualified.find(exp.TableColumn):  # a whole row
        raise UnsafeSQLError(_COLUMN_REFUSED)
    # qualify leaves a name it cannot resolve unqualified (as inside an aggregate in HAVING): only an output
    # alias of its own SELECT may stay that way.
    for column in qualified.find_all(exp.Column):
        select = column.parent_select
        aliases = {projection.alias_or_name for projection in select.expressions} if select else set()
        if not column.table and column.name not in aliases:
            raise UnsafeSQLError(_COLUMN_REFUSED)
    _check_alias_scopes(qualified)


def _check_derived_tables(tree: exp.Select) -> None:
    """A subquery in FROM gives each column a name Postgres gives it too: a column's own, `*` or an alias.

    sqlglot names other columns in its own way ('x' is x, count(*) is _col_0) and takes the alias of a star,
    which Postgres drops. Postgres has no such column and runs s.x as the function call x(s).
    """
    for clause in tree.find_all(exp.From, exp.Join):
        source = clause.this
        while isinstance(source, exp.Subquery):
            source = source.this
        if isinstance(source, exp.Select) and not all(map(_has_known_name, source.expressions)):
            raise UnsafeSQLError(_COLUMN_REFUSED)


def _has_known_name(column: exp.Expr) -> bool:
    if isinstance(column, exp.Alias):
        return not column.this.unnest().is_star
    return isinstance(column, (exp.Column, exp.Star))


def _check_alias_scopes(qualified: exp.Select) -> None:
    """A name that only a subquery has must be a column of every FROM item its qualifier could mean.

    sqlglot and Postgres do not see the same FROM items in JOIN ... ON and in a derived table. An alias used
    again in a SELECT further out may then mean either item, and Postgres calls a function for a name the item
    does not have. The columns of the four tables are not names of functions.
    """
    items = list(qualified.find_all(exp.Table, exp.Subquery))
    for column in qualified.find_all(exp.Column):
        may_call = column.table and not column.is_star and column.name not in _TABLE_COLUMNS
        select = column.parent_select if may_call else None
        while select:
            for item in items:
                same_name = item.parent_select is select and item.alias_or_name == column.table
                if same_name and column.name not in _column_names(item):
                    raise UnsafeSQLError(_COLUMN_REFUSED)
            select = select.parent_select


def _column_names(item: exp.Expr) -> list[str]:
    """The columns of a FROM item; a parenthesized join counts as its first item."""
    while isinstance(item, exp.Subquery):
        item = item.this
    return item.named_selects if isinstance(item, exp.Select) else SCHEMA_COLUMNS[item.name]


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
