from collections.abc import Collection
from typing import Generator, Callable
import pandas as pd
import polars as pl
import warnings
from dataclasses import dataclass, field
from sqlalchemy.schema import CreateTable
from sqlalchemy import create_engine, inspect, MetaData
from sqlalchemy.sql import text
from sqlalchemy.engine import Engine, Connection, URL
from pandas.io.sql import get_schema
import re

from .database import Database
from blendsql.common.logger import logger, Color
from blendsql.db.utils import double_quote_escape, truncate_df_content, LazyTables


@dataclass
class SQLAlchemyDatabase(Database):
    db_url: URL = field()

    engine: Engine = field(init=False)
    con: Connection = field(init=False)

    def __post_init__(self):
        self.lazy_tables = LazyTables()
        self.engine = create_engine(self.db_url)
        self.con = self.engine.connect()
        self.metadata = MetaData()
        self.metadata.reflect(bind=self.engine)

    def _reset_connection(self):
        """Reset connection, so that temp tables are cleared."""
        self.con.close()
        self.con = self.engine.connect()
        # Discard any un-materialized CTEs (e.g. if the last query raised an error)
        self.lazy_tables.clear()

    def tables(self) -> list[str]:
        return inspect(self.engine).get_table_names()

    def iter_columns(self, tablename: str) -> Generator[str, None, None]:
        if tablename in self.tables():
            for column_data in inspect(self.engine).get_columns(tablename):
                yield column_data["name"]

    def schema_string(
        self,
        table_to_description: dict[str, str],
        use_tables: Collection[str] | None = None,
    ) -> str:
        create_table_stmts = []
        for table in self.metadata.sorted_tables:
            if use_tables:
                if table.name not in use_tables:
                    continue
            create_table_stmt = str(CreateTable(table)).strip()
            description = table_to_description.get(table.name, None)
            if description:
                create_table_stmt = f"-- {description}\n" + create_table_stmt
            create_table_stmts.append(create_table_stmt)
        return "\n\n".join(create_table_stmts)

    def to_serialized(
        self,
        num_rows: int = 3,
        truncate_content: int = 300,
        use_tables: Collection[str] | None = None,
        table_to_description: dict[str, str] | None = None,
        include_content: str | Collection[str] = "all",
        use_bridge_encoder: bool = False,
        question: str | None = None,
        context_formatter: Callable[[pd.DataFrame], str] = lambda df: df.to_markdown(
            index=False
        ),
    ) -> str:
        """Returns a string representation of the database, with example rows."""
        from .bridge_content_encoder import get_database_matches

        if table_to_description is None:
            table_to_description = {}

        serialized_db = []
        for tablename in self.tables():
            if use_tables is not None:
                if tablename not in use_tables:
                    continue
            serialized_db.append(
                self.schema_string(
                    table_to_description=table_to_description, use_tables=[tablename]
                )
            )
            if include_content != "all":
                if tablename not in include_content:
                    serialized_db.append("\n")
                    continue
            get_rows_query = (
                f'SELECT * FROM "{double_quote_escape(tablename)}" LIMIT {num_rows}'
            )
            total_num_rows = self.execute_to_list(
                f'SELECT COUNT(*) FROM "{double_quote_escape(tablename)}"'
            )[0]
            serialized_db.append("/*")
            serialized_db.append(
                f"{num_rows} example rows:"
                if num_rows < total_num_rows
                else "Entire table:"
            )
            rows = self.execute_to_df(get_rows_query)
            if truncate_content is not None:
                # Truncate long strings
                rows = truncate_df_content(rows, truncate_content)
                serialized_db.append(get_rows_query)
            serialized_db.append(f"{context_formatter(rows)}")
            serialized_db.append("*/\n")
            if use_bridge_encoder:
                bridge_hints = []
                column_str_with_values = "{table}.{column} ( {values} )"
                value_sep = " , "
                for columnname in self.iter_columns(tablename):
                    matches = get_database_matches(
                        question=question,
                        table_name=tablename,
                        column_name=columnname,
                        db=self,
                    )
                    if matches:
                        bridge_hints.append(
                            column_str_with_values.format(
                                table=tablename,
                                column=columnname,
                                values=value_sep.join(matches),
                            )
                        )
                if len(bridge_hints) > 0:
                    serialized_db.append(
                        "Here are some values that may be useful: "
                        + " , ".join(bridge_hints)
                    )
        return "\n".join(serialized_db).strip()

    def to_temp_table(self, df: pl.DataFrame, tablename: str):
        if isinstance(df, pl.LazyFrame):
            df = df.collect()

        pd_df = df.to_pandas(use_pyarrow_extension_array=True)

        self.con.execute(text(f'DROP TABLE IF EXISTS "{tablename}"'))

        create_table_stmt = get_schema(pd_df, name=tablename, con=self.con).strip()
        # Insert 'TEMP' keyword
        create_table_stmt = re.sub(
            r"^CREATE TABLE", "CREATE TEMP TABLE", create_table_stmt
        )
        logger.debug(Color.quiet_sql(create_table_stmt))
        self.con.execute(text(create_table_stmt))
        # Polars today just uses `pd.to_sql` if we pass a sqlalchemy connection
        # https://docs.pola.rs/api/python/stable/reference/api/polars.DataFrame.write_database.html
        # So, `polars.DataFrame.write_database` isn't any faster
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*is not found exactly as such in the database.*"
            )
            pd_df.to_sql(name=tablename, con=self.con, if_exists="append", index=False)

    def execute_to_df(
        self, query: str, params: dict | None = None, lazy: bool = True, **_
    ) -> pl.DataFrame:
        """
        Execute the given query and return results as dataframe.

        Args:
            query: The SQL query to execute. Can use `named` paramstyle from PEP 249
                https://peps.python.org/pep-0249/#paramstyle
            params: Dict containing mapping from name to value.

        Returns:
            pd.DataFrame

        Examples:
            ```python
            from blendsql.db import SQLite
            db = SQLite("./path/to/database.db")
            db.execute_query("SELECT * FROM t WHERE c = :v", {"v": "value"})
            ```
        """
        # DuckDB doesn't allow duplicate column names, but other databases do
        # So on a join, where we have the same colum in diff tables,
        #   we may get the same columnname appearing twice. Polars raises an error at this.
        df_pandas = pd.read_sql(text(query), self.con, params=params)
        cols = pd.Series(df_pandas.columns)
        for dup in cols[cols.duplicated()].unique():
            mask = cols == dup
            cols[mask] = [f"{dup}_{i}" if i != 0 else dup for i in range(mask.sum())]
        df_pandas.columns = cols
        return pl.LazyFrame(df_pandas) if lazy else pl.DataFrame(df_pandas)

    def execute_to_list(self, query: str, to_type: Callable = lambda x: x) -> list:
        """A lower-level execute method that doesn't use the pandas processing logic.
        Returns results as a tuple.
        """
        result = self.con.execute(text(query)).fetchall()
        return [to_type(row[0]) for row in result]
