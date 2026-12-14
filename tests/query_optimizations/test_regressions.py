import pandas as pd
import pytest

from blendsql import BlendSQL
from blendsql.db import Pandas
from blendsql.ingredients import MapIngredient
from tests.utils import test_starts_with


class record_context(MapIngredient):
    """Returns the global context it was passed, as a string, for each value."""

    def run(self, values: list[str], global_subtable_context=None, **kwargs):
        context = (
            None
            if global_subtable_context is None
            else "|".join(global_subtable_context.to_series().cast(str).to_list())
        )
        return [context for _ in values]


@pytest.fixture
def bsql() -> BlendSQL:
    return BlendSQL(
        {
            "t": pd.DataFrame(
                {"name": ["apple", "carrot"], "note": ["a fruit", "a vegetable"]}
            )
        },
        ingredients={record_context, test_starts_with},
    )


@pytest.mark.cpu_only
def test_map_context_column_ref(bsql):
    """A `ColumnRef` passed to `context` should pass the column's values,
    not the literal string 't.note'."""
    smoothie = bsql.execute(
        "SELECT name, {{record_context('q', t.name, context=t.note)}} AS c FROM t"
    )
    assert smoothie.df()["c"].tolist() == ["a fruit|a vegetable"] * 2


@pytest.mark.cpu_only
def test_unreferenced_cte_not_executed(bsql):
    """A CTE containing an ingredient which is never used shouldn't be executed."""
    smoothie = bsql.execute(
        """
        WITH unused AS (
            SELECT * FROM t WHERE {{test_starts_with('a', t.name)}} = TRUE
        ) SELECT name FROM t
        """
    )
    assert smoothie.df()["name"].tolist() == ["apple", "carrot"]
    assert smoothie.meta.num_values_passed == 0


@pytest.mark.cpu_only
def test_lazy_tables_not_shared_or_leaked():
    db1 = Pandas({"t": pd.DataFrame({"name": ["apple"]})})
    db2 = Pandas({"t": pd.DataFrame({"name": ["apple"]})})
    assert db1.lazy_tables is not db2.lazy_tables

    bsql = BlendSQL(db1)  # No model passed, so the CTE will raise an error
    with pytest.raises(Exception):  # noqa: B017
        bsql.execute(
            "WITH x AS (SELECT * FROM t WHERE {{LLMMap('q?', t.name)}} = TRUE) SELECT * FROM x"
        )
    assert len(db1.lazy_tables) == 0
