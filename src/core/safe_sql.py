"""The SQL guard: one tenant-filtered, row-limited SELECT over the four clinical tables.

`guard_sql` refuses every statement that is too large to be a clinician's question, and every other one but
a plain SELECT whose tables, columns, functions, cast types and syntax are on an allow-list. It then rewrites
each table reference into a subquery filtered on the caller's tenant and sets the outermost row limit. A
refusal is `UnsafeSQLError` with one fixed sentence per rule, never the statement's text
(docs/contracts/api.md maps it to HTTP 422).
"""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.qualify_columns import validate_qualify_columns
from sqlglot.tokens import Token, TokenType

from src.core.constants import SCHEMA_COLUMNS
from src.core.errors import UnsafeSQLError
from src.core.schemas import TenantID
from src.core.sql_parser import (
    ALLOWED_CAST_TYPES,
    ALLOWED_FUNCTIONS,
    ALLOWED_NODES,
    NODE_ARGS,
    NOT_PLAIN_SELECT,
    POSTGRES,
    SelectParser,
    is_expected,
)

__all__ = ["ALLOWED_CAST_TYPES", "ALLOWED_FUNCTIONS", "ALLOWED_NODES", "ROW_LIMIT", "guard_sql"]

ROW_LIMIT = 100

# The largest statement the guard reads, checked before sqlglot's parser sees it.
MAX_SQL_CHARS = 2000
MAX_BRACKET_DEPTH = 10
MAX_TOKENS = 600
MAX_NUMBER_DIGITS = 30
# What a statement may hold, checked before its names are looked up.
MAX_SELECTS = 6
MAX_DERIVED_DEPTH = 2

_OPENING = frozenset({TokenType.L_PAREN, TokenType.L_BRACKET, TokenType.L_BRACE})
_CLOSING = frozenset({TokenType.R_PAREN, TokenType.R_BRACKET, TokenType.R_BRACE})

_CAST_TYPES = frozenset(exp.DataType.build(name, dialect=POSTGRES).this for name in ALLOWED_CAST_TYPES)
_TABLE_COLUMNS = frozenset().union(*SCHEMA_COLUMNS.values())
_SCHEMA = {table: dict.fromkeys(columns, "text") for table, columns in SCHEMA_COLUMNS.items()}

_NOT_ONE_STATEMENT = "The query must be exactly one valid SQL statement."
_TABLE_REFUSED = "The query reads a table that is not allowed."
_COLUMN_REFUSED = "The query names a column that is not allowed."
_FUNCTION_REFUSED = "The query calls a function that is not allowed."
_CAST_REFUSED = "The query casts to a type that is not allowed."
_SYNTAX_REFUSED = "The query uses SQL syntax that is not allowed."
_TOO_DEEP = "The query is nested too deeply to check."
_TOO_LONG = f"The query is longer than {MAX_SQL_CHARS} characters."
_TOO_MANY_TOKENS = f"The query has more than {MAX_TOKENS} words and symbols."
_BRACKETS_TOO_DEEP = "The brackets of the query are nested too deeply."
_NUMBER_REFUSED = "The query has a number that is too long or in exponent form."
_TOO_MANY_SELECTS = f"The query has more than {MAX_SELECTS} SELECTs."
_DERIVED_TOO_DEEP = f"The query nests more than {MAX_DERIVED_DEPTH} subqueries in FROM."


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
    tokens = _small_tokens(sql)
    parsed = _parse_one_select(sql, tokens)
    _check_nesting(parsed)
    tree = _checked_select(parsed)
    filtered = _filter_tables(tree, tenant_id)
    limit = _row_limit(filtered)
    # Every identifier goes out quoted, so a name sqlglot read as a column (user, current_role) can never run
    # as one of Postgres's keyword functions; comments are left out of the text that runs.
    limited = filtered.limit(limit)
    with _sqlglot_call():
        text = limited.sql(dialect=POSTGRES, identify=True, comments=False)
    _check_sendable(text)
    # The text is what runs, so it is read and checked again: sqlglot writes some calls under another name
    # (max(a, b) goes out as GREATEST) and some parts of a statement as plain text.
    _check_rewrite(_checked_select(_parse_one_select(text, _tokens(text))), tenant_id, limit)
    return text


def _tokens(sql: str) -> list[Token]:
    try:
        return POSTGRES.tokenize(sql)
    except SqlglotError:
        raise UnsafeSQLError(_NOT_ONE_STATEMENT) from None


def _small_tokens(sql: str) -> list[Token]:
    """The tokens of `sql`, which is refused when it is too large for a clinician's question."""
    if len(sql) > MAX_SQL_CHARS:
        raise UnsafeSQLError(_TOO_LONG)
    tokens = _tokens(sql)
    depth = 0
    for token in tokens:
        if token.token_type in _OPENING:
            depth += 1
            if depth > MAX_BRACKET_DEPTH:
                raise UnsafeSQLError(_BRACKETS_TOO_DEEP)
        elif token.token_type in _CLOSING:
            depth = max(0, depth - 1)
    if len(tokens) > MAX_TOKENS:
        raise UnsafeSQLError(_TOO_MANY_TOKENS)
    for number in (token.text for token in tokens if token.token_type == TokenType.NUMBER):
        if "e" in number.lower() or sum(map(str.isdigit, number)) > MAX_NUMBER_DIGITS:
            raise UnsafeSQLError(_NUMBER_REFUSED)
    return tokens


def _check_nesting(tree: exp.Select) -> None:
    if sum(1 for _ in tree.find_all(exp.Select)) > MAX_SELECTS:
        raise UnsafeSQLError(_TOO_MANY_SELECTS)
    derived = {id(select): select for select in _derived_selects(tree)}
    for select in derived.values():
        depth = 0
        while select:
            depth += id(select) in derived
            select = select.parent_select
        if depth > MAX_DERIVED_DEPTH:
            raise UnsafeSQLError(_DERIVED_TOO_DEEP)


def _check_sendable(text: str) -> None:
    """Postgres takes UTF-8 text and reads it up to the first NUL."""
    try:
        text.encode()
    except UnicodeEncodeError:
        raise UnsafeSQLError(_NOT_ONE_STATEMENT) from None
    if "\0" in text:
        raise UnsafeSQLError(_NOT_ONE_STATEMENT)


def _checked_select(tree: exp.Select) -> exp.Select:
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


def _parse_one_select(sql: str, tokens: list[Token]) -> exp.Select:
    """One statement, at most one `;` and only at its end, starting with SELECT; unquoted names folded."""
    semicolons = [i for i, token in enumerate(tokens) if token.token_type == TokenType.SEMICOLON]
    if not tokens or semicolons not in ([], [len(tokens) - 1]):
        raise UnsafeSQLError(_NOT_ONE_STATEMENT)
    # No allowed syntax uses [, and sqlglot reads what follows it several times at each nesting level.
    if any(token.token_type == TokenType.L_BRACKET for token in tokens):
        raise UnsafeSQLError(_SYNTAX_REFUSED)
    if tokens[0].token_type != TokenType.SELECT:
        raise UnsafeSQLError(NOT_PLAIN_SELECT)
    with _sqlglot_call():
        parsed = SelectParser(dialect=POSTGRES).parse(tokens, sql)
    statements = [node for node in parsed if not isinstance(node, exp.Semicolon)]  # a comment after the `;`
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise UnsafeSQLError(NOT_PLAIN_SELECT)
    return normalize_identifiers(statements[0], dialect=POSTGRES)


def _check_plain_select(tree: exp.Select) -> None:
    """WITH, UNION / INTERSECT / EXCEPT, SELECT INTO and locking clauses are refused at any depth."""
    if tree.find(exp.With, exp.SetOperation, exp.Into, exp.Lock):
        raise UnsafeSQLError(NOT_PLAIN_SELECT)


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
    # Postgres has no count(DISTINCT a, b); sqlglot writes it as a CASE that repeats every argument.
    if any(len(distinct.expressions) > 1 for distinct in tree.find_all(exp.Distinct)):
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
            if key not in NODE_ARGS[type(node)].split() or not all(is_expected(node, v) for v in values):
                raise UnsafeSQLError(_SYNTAX_REFUSED)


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
    """Every column is a SCHEMA_COLUMNS column of a table in scope, a subquery column or an output alias.

    An output alias may stand in GROUP BY, ORDER BY and DISTINCT ON, as in Postgres.
    """
    _check_derived_tables(tree)
    with _sqlglot_call():
        try:
            # A chain of aliases, each naming the last one twice, would double at each link when expanded.
            qualified = qualify(
                _having_in_where(tree),
                schema=_SCHEMA,
                dialect=POSTGRES,
                expand_alias_refs=False,
                validate_qualify_columns=False,
            )
            _drop_output_aliases(qualified)
            validate_qualify_columns(qualified)
        except SqlglotError:
            raise UnsafeSQLError(_COLUMN_REFUSED) from None
    if qualified.find(exp.TableColumn):  # a whole row
        raise UnsafeSQLError(_COLUMN_REFUSED)
    if not all(column.table for column in qualified.find_all(exp.Column)):
        raise UnsafeSQLError(_COLUMN_REFUSED)
    _check_alias_scopes(qualified)


def _having_in_where(tree: exp.Select) -> exp.Select:
    """A copy with each HAVING moved to WHERE: in HAVING qualify only looks names up if it expands aliases."""
    copy = tree.copy()
    for having in list(copy.find_all(exp.Having)):
        having.parent.where(having.this, copy=False)
        having.pop()
    return copy


def _drop_output_aliases(qualified: exp.Select) -> None:
    for column in list(qualified.find_all(exp.Column)):
        select = column.parent_select
        in_place = not column.table and _clause(column, select) in ("group", "order", "distinct")
        if in_place and column.name in select.named_selects:
            column.replace(exp.null())


def _clause(node: exp.Expr, select: exp.Select) -> str:
    """The part of `select` that `node` stands in."""
    while node.parent is not select:
        node = node.parent
    return node.arg_key


def _derived_selects(tree: exp.Select) -> Iterator[exp.Select]:
    """The subqueries in FROM, at any depth; one may stand in more than one pair of parentheses."""
    for clause in tree.find_all(exp.From, exp.Join):
        source = clause.this
        while isinstance(source, exp.Subquery):
            source = source.this
        if isinstance(source, exp.Select):
            yield source


def _check_derived_tables(tree: exp.Select) -> None:
    """A subquery in FROM gives each column a name Postgres gives it too: a column's own, `*` or an alias.

    sqlglot names other columns in its own way ('x' is x, count(*) is _col_0) and takes the alias of a star,
    which Postgres drops. Postgres has no such column and runs s.x as the function call x(s).
    """
    for select in _derived_selects(tree):
        if not all(map(_has_known_name, select.expressions)):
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
