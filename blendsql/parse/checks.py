# This file contains sqlglot-based functions that return a boolean
from sqlglot import exp
from functools import lru_cache

from .utils import get_first_child


def get_ingredient_count(node) -> int:
    return len(get_ingredient_nodes(node))


def get_ingredient_nodes(node) -> list:
    return list(node.find_all(exp.BlendSQLFunction))


def all_terminals_are_true(node: exp.Expression) -> bool:
    """
    Check if all terminal nodes of a given node are TRUE booleans.

    Args:
        node (exp.Expression): The root expression node to check.

    Returns:
        bool: True if all terminal nodes are TRUE booleans, False otherwise.
    """
    for n in node.walk():
        try:
            get_first_child(n)
        except StopIteration:
            if n != exp.true():
                return False
    return True


def ingredients_only_in_top_select(node: exp.Expression) -> bool:
    """
    Check if all `STRUCT` nodes are only found in the top-level SELECT statement.

    Args:
        node (exp.Expression): The root expression node to check.

    Returns:
        bool: True if all `STRUCT` nodes are only found in the top-level SELECT statement, False otherwise.
    """
    # Nested selects (e.g. `FROM (SELECT ...) AS t`, `WHERE x IN (SELECT ...)`) are fine,
    #   as long as they don't contain an ingredient: the count comparison below checks this.
    top_select = node if isinstance(node, exp.Select) else node.find(exp.Select)
    # The top-level select needs its own `FROM`, so that we can execute the rest of it
    #   (e.g. not `SELECT NOT EXISTS (SELECT ... FROM t) OR {{A()}}`)
    if top_select is None or top_select.args.get("from_") is None:
        return False
    # Check if the only ingredient nodes are found in top-level select expression
    num_ingredients_in_select = sum(
        [get_ingredient_count(i) for i in top_select.expressions]
    )
    if num_ingredients_in_select == 0:
        return False
    return num_ingredients_in_select == get_ingredient_count(node)


def in_subquery(node: exp.Expression) -> bool:
    _ancestor = node.find_ancestor(exp.Select)
    if _ancestor is not None:
        return _ancestor.find_ancestor(exp.Select) is not None
    return False


def in_cte(node: exp.Expression, return_name: bool = False):
    p = node.parent
    if p is not None:
        if p.find(exp.CTE):
            table_alias = p.find(exp.TableAlias)
            if table_alias is not None:
                return (True, table_alias.name) if return_name else True
    return (False, None) if return_name else False


def ingredient_alias_in_query_body(node: exp.Expression) -> bool:
    """Check if an alias created from an ingredient is used in the main query body.

    Examples:
        ```sql
        SELECT Name,
        {{LLMMap('Contains a superlative?', 'parks::Description')}} AS "Contains Superlative"
        FROM parks
        GROUP BY "Contains Superlative"
        ```
        Returns `True`

        ```sql
        SELECT Name,
        {{LLMMap('Contains a superlative?', 'parks::Description')}} AS "Contains Superlative"
        FROM parks
        ```
        Returns `False`
    """
    # TODO: is there a way to return false if generator is empty

    @lru_cache
    def get_referenced_columns(node: exp.Expression) -> set:
        """Returns set of all referenced columns in body of query
        (i.e. not in select statement)
        """
        return set([i.name for i in node.find_all(exp.Column)])

    for n in node.find_all(exp.Alias):
        ref_columns = get_referenced_columns(node)
        if n.find(exp.BlendSQLFunction):
            if n.alias in ref_columns:
                return True

    return False


def should_isolate_paren(node: exp.Paren) -> bool:
    """Whether a parenthesized expression should be executed as its own subquery.

    This is only useful inside a `WHERE` clause, when the parentheses are combined
    with an `OR` / `NOT`, e.g. `WHERE ({{A()}} AND x = 1) OR y = 2`: running
    `SELECT * FROM t WHERE {{A()}} AND x = 1` first lets us push `x = 1` down to `A()`.

    We don't isolate:
        - Parentheses outside a `WHERE` (e.g. `SELECT CASE WHEN c THEN ({{A()}}) END`):
            these aren't filters, and executing them as one would drop the `WHERE`.
        - Parentheses that are a (possibly negated) top-level conjunct of the `WHERE`
            (e.g. `WHERE x = 1 AND ({{A()}} OR {{B()}})`): isolating them would drop
            their sibling predicates, so `A()` and `B()` would run on the whole table.
            The enclosing `SELECT` handles these, with its usual predicate pushdown.
    """
    clause = node.find_ancestor(exp.Where, exp.Select)
    if not isinstance(clause, exp.Where):
        return False
    parent = node.parent
    while isinstance(parent, (exp.And, exp.Paren, exp.Not)):
        parent = parent.parent
    return parent is not clause


def is_isolated_scope(node: exp.Expression) -> bool:
    """Whether `node` is executed as its own subquery by `get_reversed_subqueries()`."""
    return isinstance(node, exp.Select) or (
        isinstance(node, exp.Paren) and should_isolate_paren(node)
    )
