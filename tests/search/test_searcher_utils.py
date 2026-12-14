import asyncio

from blendsql.search.searcher import run_coroutine_sync
from blendsql.ingredients.builtin.map.prompts import format_basic_continuation


async def _double(x: int) -> int:
    await asyncio.sleep(0)
    return x * 2


def test_run_coroutine_sync_without_running_loop():
    assert run_coroutine_sync(_double(2)) == 4


def test_run_coroutine_sync_inside_running_loop():
    # Searchers like `TavilySearch` get called synchronously from the async `LLMMap.run`
    async def caller():
        return run_coroutine_sync(_double(3))

    assert asyncio.run(caller()) == 6


def _format(context):
    return format_basic_continuation(
        question="What year was {} born?",
        value="Ryan Lochte",
        column_name="Name",
        additional_args=None,
        additional_args_columnnames=None,
        context=context,
        options=None,
    )


def test_basic_continuation_with_searcher_list_context():
    s = _format(["Ryan Lochte (born August 3, 1984) is an American swimmer."])
    assert "born August 3, 1984" in s


def test_basic_continuation_with_plain_text_context():
    s = _format("doc one | doc two")
    assert "doc one | doc two" in s


def test_basic_continuation_with_json_context():
    s = _format('{"Name": ["Ryan Lochte"]}')
    assert '"extra_context": {' in s
