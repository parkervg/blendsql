import asyncio
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Coroutine


def run_coroutine_sync(coro: Coroutine) -> Any:
    """Run a coroutine to completion from synchronous code.

    Searchers are invoked synchronously, but may be called from inside an
    already-running event loop (e.g. from the async `LLMMap.run`), where
    `asyncio.run()` raises. In that case, run the coroutine on a fresh
    event loop in a separate thread.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


@dataclass
class Searcher:
    k: int | None = field(default=1)

    @abstractmethod
    def __call__(self, query: str | list[str], k: str | None = None) -> list[list[str]]:
        ...
