import sqlite3

import pandas as pd
import pytest

from blendsql import BlendSQL
from blendsql.db import Pandas, SQLite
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


PEOPLE = pd.DataFrame(
    {
        "id": list(range(10)),
        "name": [
            "Alice",
            "Bob",
            "Anna",
            "Brian",
            "Amy",
            "Ben",
            "Abe",
            "Bella",
            "Ada",
            "Bill",
        ],
        "age": [20, 25, 30, 35, 40, 45, 50, 55, 60, 65],
    }
)


@pytest.fixture(params=["duckdb", "sqlite"])
def people_bsql(request, tmp_path) -> BlendSQL:
    if request.param == "duckdb":
        db = Pandas({"people": PEOPLE})
    else:
        path = tmp_path / "people.db"
        with sqlite3.connect(path) as con:
            PEOPLE.to_sql("people", con, index=False)
        db = SQLite(str(path))
    return BlendSQL(db, ingredients={test_starts_with})


def _sql(bsql, query):
    return bsql.db.execute_to_df(query, lazy=False).to_pandas()


@pytest.mark.cpu_only
def test_paren_conjunct_keeps_pushdown(people_bsql):
    """`x AND (A OR B)`: A and B should only see rows where `x` holds."""
    smoothie = people_bsql.execute(
        """
        SELECT name FROM people WHERE people.age >= 50
        AND ({{test_starts_with('A', people.name)}} = TRUE OR {{test_starts_with('Be', people.name)}} = TRUE)
        ORDER BY name
        """
    )
    expected = _sql(
        people_bsql,
        "SELECT name FROM people WHERE age >= 50 AND (name LIKE 'A%' OR name LIKE 'Be%') ORDER BY name",
    )
    assert smoothie.df()["name"].tolist() == expected["name"].tolist()
    # 4 rows have age >= 50, and each of the 2 ingredients sees each of them at most once
    assert smoothie.meta.num_values_passed <= 8


@pytest.mark.cpu_only
def test_paren_in_select_keeps_where(people_bsql):
    """An ingredient inside parentheses in the SELECT list still gets the WHERE pushed down."""
    smoothie = people_bsql.execute(
        """
        SELECT name, CASE WHEN people.age > 0 THEN ({{test_starts_with('A', people.name)}}) END AS a
        FROM people WHERE people.age >= 50 ORDER BY name
        """
    )
    assert smoothie.df()["name"].tolist() == ["Abe", "Ada", "Bella", "Bill"]
    assert smoothie.meta.num_values_passed == 4


@pytest.mark.cpu_only
def test_map_after_subquery_map_uses_pushdown(people_bsql):
    """A Map ingredient run after another subquery's Map on the same table
    (i.e. once a session table exists) should still only see this subquery's rows."""
    smoothie = people_bsql.execute(
        """
        SELECT name FROM people
        WHERE people.id IN (SELECT people.id FROM people WHERE {{test_starts_with('A', people.name)}} = TRUE)
        AND people.age >= 50
        AND {{test_starts_with('Ad', people.name)}} = TRUE
        """
    )
    assert smoothie.df()["name"].tolist() == ["Ada"]
    # 10 values for the subquery, then only the 4 rows with age >= 50
    assert smoothie.meta.num_values_passed == 14


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "condition",
    [
        "NOT {{test_starts_with('A', people.name)}} = TRUE",
        "NOT ({{test_starts_with('A', people.name)}} = TRUE)",
    ],
)
def test_negated_ingredient(people_bsql, condition):
    """`NOT {{A()}} = TRUE` used to be pushed down as `NOT TRUE`, returning no rows."""
    smoothie = people_bsql.execute(
        f"SELECT name FROM people WHERE people.age >= 50 AND {condition} ORDER BY name"
    )
    assert smoothie.df()["name"].tolist() == ["Bella", "Bill"]
    assert smoothie.meta.num_values_passed == 4


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "query,expected_sql,expected_values",
    [
        (
            # Derived table
            "SELECT t.name, {{test_starts_with('A', t.name)}} AS a FROM (SELECT DISTINCT name, age FROM people) AS t ORDER BY t.age DESC LIMIT 3",
            "SELECT name, name LIKE 'A%' AS a FROM people ORDER BY age DESC LIMIT 3",
            3,
        ),
        (
            # `IN` subquery
            "SELECT people.name, {{test_starts_with('A', people.name)}} AS a FROM people WHERE people.id IN (SELECT people.id FROM people WHERE people.age > 30) ORDER BY people.age LIMIT 2",
            "SELECT name, name LIKE 'A%' AS a FROM people WHERE age > 30 ORDER BY age LIMIT 2",
            2,
        ),
    ],
)
def test_limit_pushdown_with_nested_select(
    people_bsql, query, expected_sql, expected_values
):
    """An ingredient only in the SELECT list should only see the rows that survive
    `ORDER BY ... LIMIT`, even when the query has an ingredient-free nested SELECT."""
    smoothie = people_bsql.execute(query)
    expected = _sql(people_bsql, expected_sql)
    assert smoothie.df().values.tolist() == expected.values.tolist()
    assert smoothie.meta.num_values_passed == expected_values


@pytest.mark.cpu_only
def test_cascade_into_or_group(people_bsql):
    """In `A AND (B OR C)`, B and C should only see rows where A is TRUE.
    C must *not* be narrowed by B: we still need C where B is FALSE."""
    smoothie = people_bsql.execute(
        """
        SELECT name FROM people WHERE people.age >= 30
        AND {{test_starts_with('A', people.name)}} = TRUE
        AND ({{test_starts_with('Ab', people.name)}} = TRUE OR {{test_starts_with('Ad', people.name)}} = TRUE)
        ORDER BY name
        """
    )
    expected = _sql(
        people_bsql,
        "SELECT name FROM people WHERE age >= 30 AND name LIKE 'A%' AND (name LIKE 'Ab%' OR name LIKE 'Ad%') ORDER BY name",
    )
    assert smoothie.df()["name"].tolist() == expected["name"].tolist() == ["Abe", "Ada"]
    # 8 rows with age >= 30 go to A; 4 of them start with 'A' (Anna, Amy, Abe, Ada),
    #   and both B and C should only see those
    assert smoothie.meta.num_values_passed == 8 + 4 + 4


@pytest.mark.cpu_only
def test_cascade_between_or_groups(people_bsql):
    """In `(A OR B) AND (C OR D)`, the group executed second should only see rows
    where the first group holds, i.e. the union of its functions' results."""
    smoothie = people_bsql.execute(
        """
        SELECT name FROM people WHERE people.age >= 30
        AND ({{test_starts_with('A', people.name)}} = TRUE OR {{test_starts_with('Be', people.name)}} = TRUE)
        AND ({{test_starts_with('Ab', people.name)}} = TRUE OR {{test_starts_with('Bi', people.name)}} = TRUE)
        ORDER BY name
        """
    )
    expected = _sql(
        people_bsql,
        "SELECT name FROM people WHERE age >= 30 AND (name LIKE 'A%' OR name LIKE 'Be%') "
        "AND (name LIKE 'Ab%' OR name LIKE 'Bi%') ORDER BY name",
    )
    assert smoothie.df()["name"].tolist() == expected["name"].tolist() == ["Abe"]
    # 8 rows have age >= 30. Whichever group runs first sees all 8 (for each of its 2 functions);
    #   the other only sees the rows where the first holds:
    #   6 for `A% OR Be%` (Anna, Amy, Abe, Ada, Ben, Bella), 2 for `Ab% OR Bi%` (Abe, Bill).
    #   Without this, all 4 functions would see all 8 rows (32).
    assert smoothie.meta.num_values_passed in (8 + 8 + 6 + 6, 8 + 8 + 2 + 2)
