from sqlglot import exp
from dataclasses import dataclass
from typing import Callable
from functools import partial
import polars as pl


from blendsql.parse import SubqueryContextManager
from blendsql.common.logger import logger, Color
from blendsql.db import Database
from blendsql.db.utils import double_quote_escape, LazyTable


@dataclass
class BinaryExprContext:
    """Holds the resolved binary expression and related metadata."""

    binary_expr: exp.Binary
    function_node: exp.Exp
    scm: SubqueryContextManager


def find_binary_expression(
    function_node: exp.Exp,
    scm: SubqueryContextManager,
) -> BinaryExprContext | None:
    """
    Resolves the function node and finds its associated binary expression.
    Returns None if no valid binary expression can be found.
    """
    function_node = scm.maybe_resolve_aliased_function(function_node)

    binary_expr = None
    if isinstance(function_node.parent.this, (exp.Binary, exp.In)):
        binary_expr = function_node.parent.this
    elif isinstance(function_node.parent, (exp.Binary, exp.In)):
        if len(list(function_node.parent.find_all(exp.BlendSQLFunction))) == 1:
            binary_expr = function_node.parent

    # Validate: binary expr exists and contains our function node
    if binary_expr is None or binary_expr.find(exp.BlendSQLFunction) != function_node:
        return None

    return BinaryExprContext(
        binary_expr=binary_expr,
        function_node=function_node,
        scm=scm,
    )


def _log_no_cascade_condition(function_node: exp.Exp, scm: SubqueryContextManager):
    logger.debug(
        Color.warning(f"Can't find filter cascade condition for context ")
        + Color.light_warning("`" + function_node.parent.sql(dialect=scm.dialect) + "`")
    )


def _log_cascade_error(e: Exception):
    logger.debug(
        Color.warning(f"Cascade filter logic failed with error: ") + Color.error(str(e))
    )


def _log_executing_cascade(sql: str):
    logger.debug(
        Color.update("Executing ")
        + Color.sql(sql, ignore_prefix=True)
        + Color.update(" to get cascade filter...", ignore_prefix=True)
    )


def execute_cascade_filter(
    function_node: exp.Exp,
    scm: SubqueryContextManager,
    transform_fn: Callable[[exp.Exp], exp.Exp],
    execute_fn: Callable[[exp.Binary], pl.LazyFrame],
):
    """
    Generic cascade filter execution.

    Args:
        function_node: The BlendSQL function node in the AST
        scm: SubqueryContextManager for context
        transform_fn: Function to transform the binary expression
        execute_fn: Function that takes the transformed binary expr and returns the result

    Returns:
        The result of execute_fn, or None if cascade filter cannot be applied.
    """
    try:
        context = find_binary_expression(function_node, scm)

        if context is None:
            _log_no_cascade_condition(function_node, scm)
            return None

        transformed_expr = context.binary_expr.transform(transform_fn)
        return execute_fn(transformed_expr)

    except Exception as e:
        _log_cascade_error(e)
        return None


def get_qa_cascade_filter(
    function_node: exp.Exp,
    scm: SubqueryContextManager,
    db: Database,
    function_result: str | int | float | tuple | bool,
):
    def transform_fn(node):
        if isinstance(node, exp.BlendSQLFunction):
            return exp.Literal(this=str(function_result), is_string=False)
        return node

    def execute_fn(transformed_expr: exp.Binary):
        # At this point, we assume we only have 1 table referenced by ingredients
        assert len(scm.stateful_columns_referenced_by_lm_ingredients) == 1

        colnames_to_select = list(
            scm.stateful_columns_referenced_by_lm_ingredients.values()
        )[0]
        tablename = list(scm.stateful_columns_referenced_by_lm_ingredients.keys())[0]
        _tablename = scm.alias_to_tablename.get(tablename, tablename)

        alias_exp = ""
        if _tablename != tablename:
            alias_exp = f"{tablename}"
            tablename = _tablename

        cascade_filter_sql = (
            f"SELECT {', '.join(colnames_to_select)} FROM {tablename} {alias_exp} "
            f"WHERE {transformed_expr.sql()}"
        )
        _log_executing_cascade(cascade_filter_sql)
        return db.execute_to_df(cascade_filter_sql)

    return execute_cascade_filter(function_node, scm, transform_fn, execute_fn)


def get_map_cascade_filter(
    function_node: exp.Exp,
    tablename: str,
    colname: str,
    scm: SubqueryContextManager,
    new_col: str,
    new_table: pl.LazyFrame,
    db: Database,
    join_key_source_tablename: str | None = None,
) -> pl.LazyFrame | None:
    # Where to look up join key(s). Should be the temp subquery table if it exists,
    # since it has already been filtered by the non-LM predicates in the query.
    join_key_source_tablename = join_key_source_tablename or tablename

    def transform_fn(node):
        if isinstance(node, exp.BlendSQLFunction):
            return exp.Column(
                this=exp.Identifier(this=double_quote_escape(new_col), quoted=True)
            )
        return node

    def execute_fn(transformed_expr: exp.Binary):
        cascade_filter_sql = (
            f"SELECT * FROM self AS {tablename} " f"WHERE {transformed_expr.sql()}"
        )
        _log_executing_cascade(cascade_filter_sql)

        tablename_or_alias = scm.tablename_to_alias.get(tablename, tablename)
        colnames_to_select = set(
            scm.stateful_columns_referenced_by_lm_ingredients[tablename_or_alias]
        )
        result = new_table.sql(cascade_filter_sql)

        # If other tables are also referenced by LM ingredients, additionally fetch
        # any columns used to join this table to those tables. `new_table` only carries
        # `colname` (plus `new_col`), so we look up the join key(s) directly against the
        # database and attach them via `colname`, letting a later Map ingredient
        # on a *different* table cascade-filter using this shared key.
        join_key_columns = scm.get_cascade_join_key_columns().get(
            tablename_or_alias, set()
        ) - {colname}
        if join_key_columns:
            join_key_colnames_sql = ", ".join(f'"{c}"' for c in join_key_columns)
            join_key_df = db.execute_to_df(
                f'SELECT DISTINCT "{colname}", {join_key_colnames_sql} '
                f'FROM "{double_quote_escape(join_key_source_tablename)}"'
            )
            result = result.join(join_key_df, on=colname, how="left")
            colnames_to_select |= join_key_columns

        return result.select(
            [
                pl.col(col)
                for col in colnames_to_select
                if col in result.collect_schema().names()
            ]
        )

    return execute_cascade_filter(function_node, scm, transform_fn, execute_fn)


def _union_cascade_filters(lazy_tables: list[LazyTable]) -> pl.LazyFrame | None:
    """Rows passing *any* of the given cascade filters.
    Returns None (i.e. no filter) unless all of them can be combined."""
    frames = []
    for lazy_table in lazy_tables:
        frame = lazy_table.collect()
        if frame is None:
            return None
        frames.append(frame.lazy() if isinstance(frame, pl.DataFrame) else frame)
    columns = [sorted(frame.collect_schema().names()) for frame in frames]
    if any(c != columns[0] for c in columns[1:]):
        # e.g. filters over different columns: a row-wise union isn't meaningful
        return None
    return pl.concat(
        [frame.select(columns[0]) for frame in frames], how="vertical_relaxed"
    ).unique()


def resolve_cascade_filter(
    requirements: list[tuple],
    executed_filters: dict[str, tuple[int, LazyTable]],
) -> LazyTable | None:
    """Picks a cascade filter satisfying `requirements` (from `get_cascade_requirements()`).

    Args:
        requirements: Requirement trees, all of which must hold.
        executed_filters: Map from a BlendSQL function name to (execution order, its cascade filter),
            for the functions executed so far.

    We use the most recently completed requirement: its filter was itself computed on
        values narrowed by the requirements before it.
        - ("func", name): that function's cascade filter, if it has been executed
        - ("or", [...]): the union of its parts, once *all* of them are available
        - ("and", [...]): the most recently completed of its parts
    """

    def resolve(requirement: tuple) -> tuple[int, LazyTable] | None:
        kind, value = requirement
        if kind == "func":
            return executed_filters.get(value)
        resolved = [resolve(r) for r in value]
        if kind == "and":
            resolved = [r for r in resolved if r is not None]
            return max(resolved, key=lambda r: r[0]) if resolved else None
        # kind == "or"
        if any(r is None for r in resolved):
            return None
        return (
            max(r[0] for r in resolved),
            LazyTable(
                collect_fn=partial(_union_cascade_filters, [r[1] for r in resolved]),
                has_blendsql_function=True,
            ),
        )

    best = resolve(("and", requirements)) if requirements else None
    return best[1] if best is not None else None
