"""The bound on how far a statement grows when Postgres replaces the columns of its subqueries in FROM.

Postgres may put a subquery's expression in place of every column that names it, so each level of nesting
multiplies the size of the statement. It does that without looking at the statement timeout. With OFFSET 0 in
each level it keeps the levels apart and returns values of that size instead.
"""

from collections.abc import Iterator

from sqlglot import exp

from src.core.errors import UnsafeSQLError

MAX_GROWTH = 10_000

_GROWS_TOO_LARGE = "The query repeats the columns of its subqueries too many times."


def check_growth(tree: exp.Select) -> None:
    if _growth(tree) > MAX_GROWTH:
        raise UnsafeSQLError(_GROWS_TOO_LARGE)


def derived_selects(tree: exp.Select) -> Iterator[exp.Select]:
    """The subqueries in FROM, at any depth; one may stand in more than one pair of parentheses."""
    for clause in tree.find_all(exp.From, exp.Join):
        source = clause.this
        while isinstance(source, exp.Subquery):
            source = source.this
        if isinstance(source, exp.Select):
            yield source


def _growth(select: exp.Select, outside: int = 1) -> int:
    """How many columns of the four tables `select` names once every column of a subquery is replaced.

    `outside` is what one column of the statement around it counts for: a subquery may name those as well.
    """
    derived = {id(s): _growth(s, outside) for s in derived_selects(select) if s.parent_select is select}
    per_column = max([outside, *derived.values()])
    total = 0
    for node in select.walk():
        if node.parent_select is not select or id(node) in derived:
            continue
        if isinstance(node, exp.Select):
            total += _growth(node, per_column)
        elif isinstance(node, (exp.Column, exp.Star)) and not isinstance(node.parent, exp.Column):
            total += per_column
    return max(1, total)
