<div align="right">
<a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" /></a>
<a><img src="https://img.shields.io/github/last-commit/parkervg/blendsql?color=green"/></a>
<a><img src="https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/parkervg/e24f1214fdff3ab086b829b5f01f85a8/raw/covbadge.json"/></a>
<a><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue"/></a>
<a href="https://colab.research.google.com/drive/1evpUkZbus2vAHjti3vKURc3ZUtu_uX0M?usp=sharing"><img src="https://colab.research.google.com/assets/colab-badge.svg" /></a>
<a href="https://discord.gg/vCv7ak3WrU"><img src="https://img.shields.io/discord/1389219790404452462?label=Discord&logo=discord&color=5865F2"/></a>
<br>
</div>

<center>
<picture>
  <img alt="blendsql" src="img/logo_light.png" width=350">
</picture>
</center>

```sql 
SELECT {{
    LLMQA(
        'Describe BlendSQL in 50 words.',
        context=(
            SELECT content[0:5000] AS "README"
            FROM read_text('https://raw.githubusercontent.com/parkervg/blendsql/main/README.md')
        )
    )
}} AS answer
```
<center>
    <i> SQL 🤝 LLMs </i>
    <b><h4>Join our <a href="https://discord.gg/vCv7ak3WrU" target="_blank">Discord server</a> for more discussion!</h4></b>
</center>

<div style="text-align: center" markdown="1">
[Paper :simple-arxiv:](https://arxiv.org/pdf/2402.17882.pdf){ .md-button } [GitHub :simple-github:](https://github.com/parkervg/blendsql){ .md-button }
</div>
<br/>

# 💻 Installation
```
pip install uv && uv pip install blendsql
```

<details>
<summary><h1>⭐ Quickstart</h1></summary>

```python
import pandas as pd

from blendsql import BlendSQL
from blendsql.models import VLLM

# Define model 
model = VLLM("prithivMLmods/gemma-4-E4B-it-FP8", base_url="http://localhost:8000/v1/")

# Prepare our BlendSQL connection
bsql = BlendSQL(
    {
        "People": pd.DataFrame(
            {
                "Name": [
                    "George Washington",
                    "John Adams",
                    "Thomas Jefferson",
                    "James Madison",
                    "James Monroe",
                    "Alexander Hamilton",
                    "Sabrina Carpenter",
                    "Charli XCX",
                    "Elon Musk",
                    "Michelle Obama",
                    "Elvis Presley",
                ],
                "Known_For": [
                    "Established federal government, First U.S. President",
                    "XYZ Affair, Alien and Sedition Acts",
                    "Louisiana Purchase, Declaration of Independence",
                    "War of 1812, Constitution",
                    "Monroe Doctrine, Missouri Compromise",
                    "Created national bank, Federalist Papers",
                    "Nonsense, Emails I Cant Send, Mean Girls musical",
                    "Crash, How Im Feeling Now, Boom Clap",
                    "Tesla, SpaceX, Twitter/X acquisition",
                    "Lets Move campaign, Becoming memoir",
                    "14 Grammys, King of Rock n Roll",
                ],
            }
        ),
        "Eras": pd.DataFrame({"Years": ["1700-1800", "1800-1900", "1900-2000", "2000-Now"]}),
    },
    model=model,
    verbose=True,
)

smoothie = bsql.execute(
    """
    SELECT * FROM People P
    WHERE P.Name IN {{
        LLMQA('First 3 presidents of the U.S?', quantifier='{3}')
    }}
    """,
    infer_gen_constraints=True, # Is `True` by default
)

smoothie.print_summary()
# ┌───────────────────┬───────────────────────────────────────────────────────┐
# │ Name              │ Known_For                                             │
# ├───────────────────┼───────────────────────────────────────────────────────┤
# │ George Washington │ Established federal government, First U.S. Preside... │
# │ John Adams        │ XYZ Affair, Alien and Sedition Acts                   │
# │ Thomas Jefferson  │ Louisiana Purchase, Declaration of Independence       │
# └───────────────────┴───────────────────────────────────────────────────────┘
# ┌──────────┬────────────────────┬───────────────┬───────────────────┬───────────────┐
# │ Time (s) │ # Generation Calls │ Prompt Tokens │ Completion Tokens │ Cached Tokens │
# ├──────────┼────────────────────┼───────────────┼───────────────────┼───────────────┤
# │ 0.274    │ 1                  │ 150           │ 14                │ 64 (43%)      │
# └──────────┴────────────────────┴───────────────┴───────────────────┴───────────────┘


smoothie = bsql.execute(
    """
    SELECT GROUP_CONCAT(Name, ', ') AS 'Names',
    {{
        LLMMap(
            'In which time period was this person born?',
            p.Name,
            options=Eras.Years
        )
    }} AS Born
    FROM People p
    GROUP BY Born
    """,
)

smoothie.print_summary()
# ┌───────────────────────────────────────────────────────┬───────────┐
# │ Names                                                 │ Born      │
# ├───────────────────────────────────────────────────────┼───────────┤
# │ George Washington, John Adams, Thomas Jefferson, J... │ 1700-1800 │
# │ Sabrina Carpenter, Charli XCX, Elon Musk              │ 2000-Now  │
# │ Michelle Obama, Elvis Presley                         │ 1900-2000 │
# └───────────────────────────────────────────────────────┴───────────┘
# ┌──────────┬────────────────────┬───────────────┬───────────────────┬───────────────┐
# │ Time (s) │ # Generation Calls │ Prompt Tokens │ Completion Tokens │ Cached Tokens │
# ├──────────┼────────────────────┼───────────────┼───────────────────┼───────────────┤
# │ 0.215    │ 11                 │ 1,851         │ 134               │ 1,056 (57%)   │
# └──────────┴────────────────────┴───────────────┴───────────────────┴───────────────┘

smoothie = bsql.execute("""
    SELECT {{
        LLMQA(
            'Describe BlendSQL in 50 words.',
            context=(
                SELECT content[0:5000] AS "README"
                FROM read_text('https://raw.githubusercontent.com/parkervg/blendsql/main/README.md')
            )
        )
    }} AS answer
""")

smoothie.print_summary()
# ┌─────────────────────────────────────────────────────┐
# │ answer                                              │
# ├─────────────────────────────────────────────────────┤
# │ BlendSQL is a tool that combines SQL with Large ... │
# └─────────────────────────────────────────────────────┘
# ┌──────────┬────────────────────┬───────────────┬───────────────────┬───────────────┐
# │ Time (s) │ # Generation Calls │ Prompt Tokens │ Completion Tokens │ Cached Tokens │
# ├──────────┼────────────────────┼───────────────┼───────────────────┼───────────────┤
# │ 0.732    │ 1                  │ 1,716         │ 54                │ 32 (2%)       │
# └──────────┴────────────────────┴───────────────┴───────────────────┴───────────────┘
```

</details>

# Summary

BlendSQL is a *superset of SQL* for problem decomposition and hybrid question-answering with LLMs.

As a result, we can *Blend* together...

- 🥤 ...operations over heterogeneous data sources (e.g. tables, text, images, audio)
- 🥤 ...the structured & interpretable reasoning of SQL with the generalizable reasoning of LLMs

### Core Design Principle: Be Lazy 😴

This is embodied in a few different ways - [early exit LLM functions when `LIMIT` clauses are used](https://github.com/parkervg/blendsql/pull/57), [don't eagerly materialize CTEs unless we need to](https://github.com/parkervg/blendsql/pull/19), [use the outputs of previous LLM functions to filter the input of future LLM functions](https://github.com/parkervg/blendsql/pull/61), etc.

But, at a higher level: Existing DBMS (database management systems) are already highly optimized, and many very smart people get paid a lot of money to keep them at the cutting-edge. Rather than reinvent the wheel, we can leverage their optimizations and only pull the subset of data into memory that is *logically required* to pass to the language model functions. We then prep the database state via temporary tables, and finally sync back to the native SQL dialect and execute. In this way, BlendSQL 'compiles to SQL'.

For more info on query execution in BlendSQL, see Section 2.4 [here](https://arxiv.org/pdf/2509.20208). 

# 📰 News
- (7/1/26) 📝New paper: [Large Databases Need Small, Open-Weight Language Models](https://arxiv.org/pdf/2606.31808)
- (5/23/26) v0.1.26: Multimodal queries over [images and audio](#multimodal-queries-images-audio), [JSON Schema](#specifying-return_type) `return_type`, [deterministic execution](#deterministic-execution), and [toggleable query optimizations](#toggling-query-optimizations)
- (2/4/26) Optimized VLLM integration, particularly for `LLMMap`
      - Define max concurrent async calls via `blendsql.config.set_async_limit(32)`
- (11/7/25) 📝New paper: [Play by the Type Rules: Inferring Constraints for Small Language Models in Declarative Programs](https://arxiv.org/abs/2509.20208)
- (5/30/25) Created a [Discord server](https://discord.gg/vCv7ak3WrU)
- (5/6/25): New blog post: [Language Models, SQL, and Types, Oh My!](https://parkervg.github.io/misc/2025/05/05/sql-llms.html)
- (5/1/25): Single-page [function documentation](https://parkervg.github.io/blendsql/reference/functions/)
- (10/26/24) New tutorial! [blendsql-by-example.ipynb](https://github.com/parkervg/blendsql/blob/main/examples/blendsql-by-example.ipynb)

# Features

- Supports many DBMS 💾
  - SQLite, PostgreSQL, DuckDB, Pandas (aka duckdb in a trenchcoat)
- Supports many model providers 🤖
  - vLLM, OpenAI, Anthropic, Gemini, Ollama
- Multimodal - pass image and audio paths to LLM functions, right alongside your text columns 🖼️🔊
- Optimized async-based parallelism with vLLM ✨
- Deterministic execution mode for reproducible experiments 🔁
- Structured outputs via JSON Schema `return_type` 🧾
- Individually toggleable query optimizations (cascade filtering, early exit, constrained decoding) for ablations 🎛️
- Write your normal queries - smart parsing optimizes what is passed to external functions 🧠
  - Traverses abstract syntax tree with [sqlglot](https://github.com/tobymao/sqlglot) to minimize LLM function calls 🌳
- Constrained decoding with [guidance](https://github.com/guidance-ai/guidance) 🚀
  - We only generate syntactically valid outputs according to query syntax + database contents
- LLM function caching, built on [diskcache](https://grantjenks.com/docs/diskcache/) 🔑

# Citation

```bibtex
@inproceedings{glenn2026large,
  title={Large Databases Need Small, Open-Weight Language Models},
  author={Glenn, Parker and Samuel, Alfy},
  booktitle={VLDB 2026 Workshop: Applied AI for Database Systems and Applications},
  year={2026}
}

@inproceedings{glenn2025play,
  title={Play by the Type Rules: Inferring Constraints for Small Language Models in Declarative Programs},
  author={Glenn, Parker and Samuel, Alfy and Liu, Daben},
  booktitle={EurIPS 2025 Workshop: AI for Tabular Data},
  year={2025}
}

@inproceedings{glenn2024blendsql,
  title={Blendsql: A scalable dialect for unifying hybrid question answering in relational algebra},
  author={Glenn, Parker and Dakle, Parag and Wang, Liang and Raghavan, Preethi},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2024},
  pages={453--466},
  year={2024}
}
```

# Acknowledgements
Special thanks to those below for inspiring this project. Definitely recommend checking out the linked work below, and citing when applicable!

- The authors of [Binding Language Models in Symbolic Languages](https://arxiv.org/abs/2210.02875)
  - This paper was the primary inspiration for BlendSQL.
- The authors of [EHRXQA: A Multi-Modal Question Answering Dataset for Electronic Health Records with Chest X-ray Images](https://arxiv.org/pdf/2310.18652)
  - One of the first publication to propose unifying model calls within SQL
  - Served as the inspiration for the [vqa-ingredient.ipynb](https://github.com/parkervg/blendsql/blob/main/examples/vqa-ingredient.ipynb) example
- The authors of [Grammar Prompting for Domain-Specific Language Generation with Large Language Models](https://arxiv.org/abs/2305.19234)
- The maintainers of the [Guidance](https://github.com/guidance-ai/guidance) library for powering the constrained decoding capabilities of BlendSQL


# Benchmarks 

On a dataset of complex questions converted to executable declarative programs (e.g. *How many test
takers are there at the school/s in a county with population over 2 million?*), **BlendSQL is 53% faster than the pandas-based LOTUS**.
See Section 4 of [Play by the Type Rules: Inferring Constraints for Small Language Models in Declarative Programs](https://arxiv.org/abs/2509.20208) for more details. 

![latency_analysis](./img/runtime_analysis.png)


### But - why not just define UDFs? 

Many DBMS allow for the creation of Python user-defined functions (UDFs), like [DuckDB](https://duckdb.org/docs/stable/clients/python/function). So why not just use those to embed language model functions instead of BlendSQL?
The below plot adds the DuckDB UDF approach to the same benchmark we did above - where DuckDB UDFs come in with at average of 133.2 seconds per query.  

![latency_analysis_with_duckdb](./img/runtime_analysis_with_duckdb.png)

The reason for this? DuckDB uses a generalized query optimizer, very good at many different optimizations. But when we introduce a UDF with an unknown cost, many values get passed to the highly expensive language model functions that could have been filtered out via vanilla SQL expressions first (`JOIN`, `WHERE`, `LIMIT`, etc.).

This highlights an important point about the value-add of BlendSQL. While you *can* just import the individual language model functions and call them on data (see [here](https://github.com/parkervg/blendsql/blob/duckdb-udf-eval/research/run-evaluate.py#L42)) - if you know the larger query context where the function output will be used, you *should* use the BlendSQL query optimizer (`bsql.execute()`), built specifically for language model functions. As demonstrated above, it makes a huge difference for large database contexts, and out-of-the-box UDFs without the ability to assign cost don't cut it.

> [!TIP]
> How do we know the BlendSQL optimizer is passing the minimal required data to the language model functions? Check out our extensive [test suite](https://github.com/parkervg/blendsql/blob/main/tests/query_optimizations/test_multi_table.py) for examples.

# Documentation 

- [Simple Row-Wise Classification](#simple-row-wise-classification)
- [Search-then-Map](#search-then-map)
    - [Specifying `return_type`](#specifying-return_type)
- [Search-then-Reduce](#search-then-reduce)
- [Extreme Multi-Label Classification](#extreme-multi-label-classification)
- [Few-Shot Prompting](#few-shot-prompting)
- [Multimodal Queries: Images & Audio](#multimodal-queries-images-audio)
    - [Multi-Column Inputs](#multi-column-inputs)
- [Deterministic Execution](#deterministic-execution)
- [Toggling Query Optimizations](#toggling-query-optimizations)
- [Inspecting Execution Metadata](#inspecting-execution-metadata)

The below examples can use this model initialization logic to define the variable `model`. See [here](https://parkervg.github.io/blendsql/reference/models/models/) for more information on blendsql models.

```python
from blendsql.models import VLLM

model = VLLM("prithivMLmods/gemma-4-E4B-it-FP8", base_url="http://localhost:8000/v1/")
```

For all the below examples, use `smoothie.print_summary()` to get an overview of the inputs and outputs.

![terminal-logging](./img/terminal-logging.png)

## Simple Row-Wise Classification 

```python
import pandas as pd
from blendsql import BlendSQL

if __name__ == "__main__":
    bsql = BlendSQL(
        {
            "posts": pd.DataFrame(
                {"content": ["I hate this product", "I love this product"]}
            )
        },
        model=model,
        verbose=True,
    )

    smoothie = bsql.execute(
        """
        SELECT {{
            LLMMap(
                'What is the sentiment of this text?',
                content,
                options=('positive', 'negative', 'neutral')
            )      
        }} AS classification FROM posts
        """
    )
    print(smoothie.df())
```

## Search-then-Map 

Some question answering tasks require hybrid reasoning - some information is present in a given table, but some information exists only in external free text documents. 

```python
import pandas as pd 

from blendsql import BlendSQL
    
bsql = BlendSQL(
    {
        "world_aquatic_championships": pd.DataFrame(
            [
                {
                    "Medal": "Silver",
                    "Name": "Dana Vollmer",
                    "Sport": "Swimming",
                    "Event": "Women's 100 m butterfly",
                    "Time/Score": "56.87",
                    "Date": "July 25",
                },
                {
                    "Medal": "Gold",
                    "Name": "Ryan Lochte",
                    "Sport": "Swimming",
                    "Event": "Men's 200 m freestyle",
                    "Time/Score": "1:44.44",
                },
                {
                    "Medal": "Gold",
                    "Name": "Rebecca Soni",
                    "Sport": "Swimming",
                    "Event": "Women's 100 m breaststroke",
                    "Time/Score": "1:05.05",
                    "Date": "July 26",
                },
                {
                    "Medal": "Gold",
                    "Name": "Elizabeth Beisel",
                    "Sport": "Swimming",
                    "Event": "Women's 400 m individual medley",
                    "Time/Score": "4:31.78",
                    "Date": "July 31",
                },
            ]
        )
    },
    model=model,
    verbose=True, # Set `verbose=True` to see the query plan as it executes
)
```

We can now create a custom function that will: 
  1) Fill in our f-string templatized question with values in the database
  2) Batch-retrieve top `k` relevant documents for each unrolled question 
  3) Batch-apply the provided language model to generate a type constrained output given the document contexts 

```python
from blendsql.search import TavilySearch, FaissVectorStore
from blendsql.ingredients import LLMMap

USE_TAVILY = True # This requires the `TAVILY_API_KEY` environment variable (e.g. call `dotenv.load_dotenv()` on a `.env` file)
if USE_TAVILY:
  context_searcher = TavilySearch(k=3)
else:
  # We can also define a local FAISS vector store
  context_searcher = FaissVectorStore(
    model_name_or_path="sentence-transformers/all-mpnet-base-v2",
    documents=[
      "Ryan Steven Lochte (/ˈlɒkti/ LOK-tee; born August 3, 1984) is an American former[2] competition swimmer and 12-time Olympic medalist.",
      "Rebecca Soni (born March 18, 1987) is an American former competition swimmer and breaststroke specialist.",
      "Elizabeth Lyon Beisel (/ˈbaɪzəl/; born August 18, 1992) is an American competition swimmer who specializes in backstroke and individual medley events."
    ],
    k=3
  )

DocumentSearchMap = LLMMap.from_args(
  context_searcher=context_searcher
)

# This line registers our new function in our `BlendSQL` connection context
# Replacement scans allow us to now reference the function by the variable name we initialized it to (`DocumentSearchMap`)
bsql.ingredients = {DocumentSearchMap} 

# Define a blendsql program to answer: 'What is the name of the oldest person who won gold?'
smoothie = bsql.execute(
    """
    SELECT Name FROM world_aquatic_championships w
    WHERE Medal = 'Gold'
    /* By default, blendsql infers type constraints given expression context. */ 
    /* So below, the return_type will be constrained to an integer (`\d+`) */ 
    ORDER BY {{DocumentSearchMap('What year was {} born?', w.Name)}} ASC LIMIT 1
    """
)

print(smoothie.df())
# ┌─────────────┐
# │ Name        │
# ├─────────────┤
# │ Ryan Lochte │
# └─────────────┘
```

To analyze the prompts we sent to the model, we can access `GLOBAL_HISTORY`. 

```python
from blendsql import GLOBAL_HISTORY

# This is a list
print(GLOBAL_HISTORY)
```

### Specifying `return_type`

Notice in the above example - what if two athletes were born in the same year, but different days? 

In this case, simply fetching the year of birth isn't enough for the ordering we need to do. For cases when the required datatype is unable to be inferred via expression context, you can override the inferred default via passing `return_type`. The following are valid. All below can be wrapped in a `List[...]` type.

| `return_type` Argument               | Regex                                                                                                  | DB Mapping Logic                                                                                                                     |
|--------------------------------------|--------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `any`                                | N.A.                                                                                                   | N.A. The DB implicitly casts the type, if type affinity is supported (e.g. SQLite does this).                                        |
| `str`                                | N.A.                                                                                                   | N.A. Same behavior as `any`, but the language model is prompted with the cue that the return type should look like a string.         |
| `int`                                | `r"-?(\d+)"`                                                                                           |                                                                                                                                      |
| `float`                              | `r"-?(\d+(\.\d+)?)"`                                                                                   |                                                                                                                                      |
| `bool`                               | `r"(t\|f\|true\|false\|True\|False)"`                                                                  |                                                                                                                                      |
| `substring` (*Only valid for LLMMap) | complicated - see https://github.com/guidance-ai/guidance/blob/main/guidance/library/_substring.py#L11 |                                                                                                                                      |
| `date`                               | `r"\d{4}-\d{2}-\d{2}"`                                                                                 | The ISO8601 is inserted into the query as a date type. This differs for different DBMS - in DuckDB, it would be `'1992-09-20'::DATE` |
| Any valid [JSON Schema](https://json-schema.org/) string | N.A. Generation is constrained to valid JSON matching the schema (including `enum`, `pattern`, `required`, etc.) | The output is parsed as JSON (or `NULL` if parsing fails). |

```python
smoothie = bsql.execute(
    """
    SELECT Name FROM world_aquatic_championships w
    WHERE Medal = 'Gold'
    /* Defining `return_type = 'date'` will constrain generation to a date format, and handle type conversion to the respective database context for you. */  
    /* For example, DuckDB and SQLite stores dates as a ISO8601 string */
    ORDER BY {{DocumentSearchMap('When was {} born?', w.Name, return_type='date')}} ASC LIMIT 1
    """
)
```

For structured outputs, pass a JSON Schema string as the `return_type`.

```sql
SELECT {{
    LLMMap(
        'Extract the brand and category of this product.',
        productDisplayName,
        productDescriptors,
        local_image_path,
        return_type='{
          "type": "object",
          "properties": {
            "brand": {
              "type": "string",
              "pattern": "^[a-z0-9 &._-]+$"
            },
            "category": {
              "type": "string",
              "enum": ["accessories", "apparel", "footwear"]
            }
          },
          "required": ["brand", "category"],
          "additionalProperties": false
        }'
    )
}} AS product_info
FROM products
```

## Search-then-Reduce  

Below we use the scalar `LLMQA` function to do a search over our documents with the question formatted with a value from the structured `european_countries` table.

```python 
import pandas as pd 

from blendsql import BlendSQL
from blendsql.search import FaissVectorStore
from blendsql.ingredients import LLMQA

bsql = BlendSQL(
    {
        "documents": pd.DataFrame(
            [
                {
                    "title": "Steve Nash",
                    "content": "Steve Nash played college basketball at Santa Clara University",
                },
                {
                    "title": "E.F. Codd",
                    "content": 'Edgar Frank "Ted" Codd (19 August 1923 – 18 April 2003) was a British computer scientist who, while working for IBM, invented the relational model for database management, the theoretical basis for relational databases and relational database management systems.',
                },
                {
                    "title": "George Washington",
                    "content": "George Washington (February 22, 1732 – December 14, 1799) was a Founding Father and the first president of the United States, serving from 1789 to 1797.",
                },
                {
                    "title": "Thomas Jefferson",
                    "content": "Thomas Jefferson (April 13, 1743 – July 4, 1826) was an American Founding Father and the third president of the United States from 1801 to 1809.",
                },
                {
                    "title": "John Adams",
                    "content": "John Adams (October 30, 1735 – July 4, 1826) was an American Founding Father who was the second president of the United States from 1797 to 1801.",
                },
            ]
        ),
        "european_countries": pd.DataFrame(
            [
                {
                    "Country": "Portugal",
                    "Area (km²)": 91568,
                    "Population (As of 2011)": 10555853,
                    "Population density (per km²)": 115.2,
                    "Capital": "Lisbon",
                },
                {
                    "Country": "Sweden",
                    "Area (km²)": 449964,
                    "Population (As of 2011)": 9088728,
                    "Population density (per km²)": 20.1,
                    "Capital": "Stockholm",
                },
                {
                    "Country": "United Kingdom",
                    "Area (km²)": 244820,
                    "Population (As of 2011)": 62300000,
                    "Population density (per km²)": 254.4,
                    "Capital": "London",
                },
            ]
        ),
    },
    model=model,
    verbose=True,
)

USE_SEARCH = True 
if USE_SEARCH:
  LLMQA = LLMQA.from_args(
    context_searcher=FaissVectorStore(
      model_name_or_path="sentence-transformers/all-mpnet-base-v2",
      documents=bsql.db.execute_to_list("SELECT DISTINCT title || ' | ' || content FROM documents"),
      k=3
    )
  )
  bsql.ingredients = {LLMQA}

smoothie = bsql.execute(
"""
SELECT {{
    LLMQA(
      'Which computer scientist is from {}?',
      /* The below subquery gets executed, and the result is inserted into the below `{}`. */
      (
        SELECT Country FROM european_countries c
        WHERE Capital = 'London'
      )
    )
}} AS answer
"""
)
print(smoothie.df())
# ┌────────────────────────┐
# │ answer                 │
# ├────────────────────────┤
# │ Edgar Frank "Ted" Codd │
# └────────────────────────┘
```


## Extreme Multi-Label Classification

```python
from blendsql import BlendSQL
from blendsql.search import HybridSearch
from blendsql.ingredients import LLMMap

MultiLabelMap = LLMMap.from_args(
    return_type_to_example={
        "list[str]": {
            "question": "What medical conditions does the patient have?",
            "examples": [
                {
                    "value": "Patient experienced severe nausea and vomiting after taking the prescribed medication. The symptoms started within 2 hours of administration and persisted for 24 hours.",
                    "column_name": "patient_description",
                    "answer": ["nausea", "vomiting", "gastrointestinal distress"],
                },
                {
                    "value": "Subject reported persistent headache and dizziness following drug treatment. These symptoms interfered with daily activities and lasted for several days.",
                    "column_name": "patient_description",
                    "answer": ["headache", "dizziness", "neurological symptoms"],
                },
            ],
        }
    },
    # Below, `a_long_list_of_unique_reactions` is a list[str] containing all 24k possible labels
    options_searcher=HybridSearch(
        documents=a_long_list_of_unique_reactions, model_name_or_path="intfloat/e5-base-v2", k=5
    ),
)

bsql = BlendSQL(
    {
        "w": {
            "patient_description": [
                "Patient complained of severe stomach pain and diarrhea after taking the medication. The gastrointestinal symptoms were debilitating and required medical attention.",
                "Subject experienced extreme fatigue and muscle weakness following medication administration. Energy levels remained critically low for 48-72 hours post-treatment.",
            ]
        },
    },
    model=model,
    verbose=True,
    ingredients=[MultiLabelMap],
)
```

Since we've configured our `MultiLabelMap` function with an `options_searcher`, for each new input to the function, it will:
1) Fetch the `k` most similar options according to our similarity criteria (in this case, Hybrid BM25 + vector search). 
2) Restrict LLM generation for each value to the `k` value-level retrieved options.

Combining this with the `return_type` and `quantifier` argument, we have a powerful multi-label predictor. 

```python
smoothie = bsql.execute(
    """
    SELECT patient_description, 
    {{
        MultiLabelMap(
            'What medical conditions does the patient have?',
            patient_description,
            return_type='list[str]',
            quantifier='{5}'
        )
    }} AS prediction
    FROM w 
    """
)
```

> [!NOTE]
> You may be asking - "In the above query, why do *we* need to specify the `return_type`? I thought the whole thing with BlendSQL was that it would infer constraints for me?"
> While that's true, type inference has a limit. If a query is just selecting the output of some generic LLM function, the expression context doesn't give us any hints as to what return type the user wants - a string? list? integer?
> In cases like these, it's important to set the `return_type` to explicitly define the output space for the model. 

## Few-Shot Prompting
For the LLM-based ingredients in BlendSQL, few-shot prompting can be vital. In `LLMMap`, `LLMQA` and `LLMJoin`, we provide an interface to pass custom type-aligned few-shot examples.
#### `LLMMap`
- [Default examples and all possible fields](https://github.com/parkervg/blendsql/blob/main/blendsql/ingredients/builtin/map/prompts.py) (`BASE_RETURN_TYPE_TO_EXAMPLE`)

```python
from blendsql import BlendSQL
from blendsql.ingredients.builtin import LLMMap

ingredients = {
    LLMMap.from_args(
        return_type_to_example={
            "bool": {
              "question": "Is this a sport?",
              "examples": [
                {
                  "value": "Soccer",
                  "column_name": "hobbies",
                  "answer": "True"
                }
              ]
            }  
        }   
    )
}

bsql = BlendSQL(db, ingredients=ingredients)
```

#### `LLMQA`
- [Default examples](https://github.com/parkervg/blendsql/blob/main/blendsql/ingredients/builtin/qa/default_examples.json)
- [All possible fields](https://github.com/parkervg/blendsql/blob/main/blendsql/ingredients/builtin/qa/examples.py)

```python
from blendsql import BlendSQL
from blendsql.ingredients.builtin import LLMQA, DEFAULT_QA_FEW_SHOT

ingredients = {
    LLMQA.from_args(
        few_shot_examples=[
            *DEFAULT_QA_FEW_SHOT,
            {
                "question": "Which weighs the most?",
                "context": {
                    "Animal": ["Dog", "Gorilla", "Hamster"],
                    "Weight": ["20 pounds", "350 lbs", "100 grams"]
                },
                "answer": "Gorilla",
                # Below are optional
                "options": ["Dog", "Gorilla", "Hamster"]
            }
        ]
    )
}

bsql = BlendSQL(db, ingredients=ingredients)
```

#### `LLMJoin`
- [Default examples](https://github.com/parkervg/blendsql/blob/main/blendsql/ingredients/builtin/join/default_examples.json)
- [All possible fields](https://github.com/parkervg/blendsql/blob/main/blendsql/ingredients/builtin/join/prompts.py)

```python
from blendsql import BlendSQL
from blendsql.ingredients.builtin import LLMJoin, DEFAULT_JOIN_FEW_SHOT

ingredients = {
  LLMJoin.from_args(
    few_shot_examples=[
      *DEFAULT_JOIN_FEW_SHOT,
      {
        "join_criteria": "Join the state to its capital.",
        "left_values": ["California", "Massachusetts", "North Carolina"],
        "right_values": ["Sacramento", "Boston", "Chicago"],
        "mapping": {
          "California": "Sacramento",
          "Massachusetts": "Boston",
          "North Carolina": "-"
        }
      }
    ],
  )
}

bsql = BlendSQL(db, ingredients=ingredients)
```

## Multimodal Queries: Images & Audio

`LLMMap` isn't limited to text. If a value passed to the function looks like an image (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, or a `data:image/...;base64` string) or audio (`.mp3`, `.wav`, `.ogg`, `.flac`, `.aac`, `.m4a`, `.webm`, or a `data:audio/...;base64` string), BlendSQL will load it and send it to the model as an image or audio input. Values can be local file paths or URLs.

This means a column of file paths in your database is all you need to start querying over multimodal data - no separate preprocessing pipeline required. Just make sure the model you're using supports the modality (e.g. gemma-4-E4B for image + audio via vLLM).

```python
import pandas as pd
from blendsql import BlendSQL

bsql = BlendSQL(
    {
        "image_data": pd.DataFrame(
            {
                "City": ["Nairobi", "Nairobi", "Arusha"],
                "ImagePath": ["images/001.jpg", "images/002.jpg", "images/003.jpg"],
            }
        ),
        "audio_data": pd.DataFrame(
            {
                "City": ["Nairobi", "Arusha"],
                "AudioPath": ["audio/001.wav", "audio/002.wav"],
            }
        ),
    },
    model=model,
)

# Which cities have both pictures and recordings of monkeys?
smoothie = bsql.execute(
    """
    SELECT DISTINCT City FROM image_data
    WHERE {{LLMMap('Does this image contain a monkey?', ImagePath)}}
    INTERSECT
    SELECT DISTINCT City FROM audio_data
    WHERE {{LLMMap('The audio contains an animal sound. Does the audio contain monkey sounds?', AudioPath)}}
    """
)
```

All the usual BlendSQL machinery applies to multimodal inputs - vanilla SQL predicates are evaluated first, so below, only images of cars with manual transmissions get sent to the model, and the `LIMIT 10` lets us exit early once we've found enough undamaged cars.

```sql
SELECT cars.vin
FROM cars, car_images
WHERE cars.car_id = car_images.car_id
AND cars.transmission = 'Manual'
AND {{
    LLMMap(
        'You will be given an image of a car or its parts. Is the vehicle damaged?',
        image_path
    )
}} = FALSE
LIMIT 10
```

### Multi-Column Inputs

`LLMMap` accepts any number of column arguments after the question. These can freely mix text, image, and audio columns - the model sees all of them together for each row.

```sql
/* Combine a product's title, description, and image to classify it */
SELECT id, {{
    LLMMap(
        'Classify the clothing item given the description and image.',
        title, descr, image_path,
        options=('shoes', 'bottoms', 'tops', 'accessories', 'N.A.')
    )
}} AS category
FROM products
```

This is also handy for pairwise comparisons over a self-join.

```sql
WITH pairs AS (
    SELECT s1.id AS id1, i1.image_path AS image1,
           s2.id AS id2, i2.image_path AS image2
    FROM products s1
    JOIN images i1 ON s1.id = i1.id
    JOIN products s2 ON s1.id < s2.id
    JOIN images i2 ON s2.id = i2.id
    WHERE s1.price < 800 AND s2.price < 800
)
SELECT id1 || '-' || id2 AS id
FROM pairs
WHERE {{
    LLMMap(
        'Do both images display objects of the same category and have the same dominant color?',
        image1,
        image2
    )
}}
```

## Deterministic Execution

By default, BlendSQL doesn't guarantee the order in which distinct values (and `options` pulled from a column) are passed to the model. In most cases this doesn't matter, but when running benchmarks or debugging a query, you'll probably want the same query to produce the same prompts in the same order every time. This matters most when using `LIMIT`, since [early exit](https://github.com/parkervg/blendsql/pull/57) means *which* rows reach the model first can change the result.

```python
from blendsql import config

config.set_deterministic(True)
```

With deterministic mode on, values and options are passed to the model in the database's original row order.

> [!TIP]
> Deterministic mode controls the *inputs* to the model. For fully reproducible outputs, you'll also want to fix the model's sampling behavior (e.g. greedy decoding or a fixed `seed` passed via `extra_body`), and set a seed for any randomness in the database itself (e.g. `SELECT setseed(0.42)` in DuckDB).

## Toggling Query Optimizations

Each of the BlendSQL query optimizations can be switched on or off - either for the whole `BlendSQL` connection, or per query in `bsql.execute()`. All are `True` by default. This is useful for ablations, or for checking how much each optimization is saving you on your own workload.

| Argument                      | Description                                                                                                                           |
|-------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| `enable_cascade_filter`       | Use the outputs of previous LLM functions to filter the inputs of future LLM functions.                                              |
| `enable_early_exit`           | Stop calling the model once a `LIMIT` clause is satisfied.                                                                            |
| `enable_constrained_decoding` | Constrain generation to valid outputs given the query context + database contents.                                                    |
| `enable_early_deduplication`  | Apply a `SELECT DISTINCT` to the inputs of an LLM function, then `LEFT JOIN` the outputs back to the base table.                     |

```python
from blendsql import BlendSQL, config
from blendsql.db import DuckDB
from blendsql.models import VLLM

config.set_async_limit(64)  # Max concurrent async calls to the model

bsql = BlendSQL(
    DuckDB(con),  # `con` is an existing `duckdb.DuckDBPyConnection`
    model=VLLM(
        "prithivMLmods/gemma-4-E4B-it-FP8",
        base_url="http://localhost:8000/v1/",
        extra_body={"temperature": 0.0},  # Any extra args to pass to the server
    ),
    enable_cascade_filter=True,
    enable_early_exit=True,
    enable_constrained_decoding=False,
)

# Override the connection-level defaults for a single query
smoothie = bsql.execute(query, enable_cascade_filter=False)
```

> [!NOTE]
> Constrained decoding with vLLM requires the server to be launched with the guidance backend: `vllm serve <model> --structured-outputs-config.backend guidance`. Enabling `--enable-prefix-caching` and `--enable-prompt-tokens-details` is also recommended, so BlendSQL can take advantage of (and report) cached prompt tokens.

## Inspecting Execution Metadata

Every `Smoothie` returned by `bsql.execute()` carries metadata about the run, which is what `smoothie.print_summary()` uses under the hood. You can also access it directly, e.g. for logging benchmark results.

```python
smoothie = bsql.execute(query)

df = smoothie.df()
print(smoothie.meta.num_values_passed)     # Number of values passed to LLM functions
print(smoothie.meta.num_generation_calls)  # Number of generation calls made to the model
print(smoothie.meta.prompt_tokens)
print(smoothie.meta.completion_tokens)
print(smoothie.meta.cached_tokens)
```
