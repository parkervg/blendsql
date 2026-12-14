from typing import Any, Sequence, Callable, Tuple
import os
from pathlib import Path
from diskcache import Cache
import platformdirs
import hashlib
import inspect
from textwrap import dedent
import aiohttp
import asyncio
from functools import partial

from blendsql.common.logger import logger, Color
from blendsql.common.typing import GenerationResult, GenerationItem
from blendsql.configure import MAX_TOKENS_KEY, DEFAULT_MAX_TOKENS, add_to_global_history

CONTEXT_TRUNCATION_LIMIT = 100


class ModelBase:
    """Parent class for all BlendSQL Models."""

    def __init__(
        self,
        model_name_or_path: str,
        base_url: str | None = None,
        api_key: str = "N/A",
        extra_body: dict | None = None,
        chat_template_kwargs: dict | None = None,
        caching: bool = False,
        **kwargs,
    ):
        from openai import AsyncOpenAI

        self.model_name_or_path = model_name_or_path
        self.caching = caching
        self.extra_body = extra_body or dict()
        # Async clients are bound to the event loop they were first used on, and
        #   each ingredient call runs in its own `asyncio.run()` loop.
        #   So, we lazily create one client per event loop (see `client` below).
        self._client_factory: Callable[[], Any] = partial(
            AsyncOpenAI, base_url=base_url, api_key=api_key
        )
        self._client = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        if chat_template_kwargs is None:
            self.chat_template_kwargs = {}
        if "chat_template_kwargs" in self.extra_body:
            self.chat_template_kwargs = self.extra_body.pop("chat_template_kwargs")
        self.cache = Cache(
            Path(platformdirs.user_cache_dir("blendsql"))
            / f"{self.model_name_or_path}.diskcache"
        )
        self._session: aiohttp.ClientSession | None = None
        self._session_loop: asyncio.AbstractEventLoop | None = None

        # Initialize counters
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.cached_tokens: int = 0
        self.num_generation_calls: int = 0
        self.num_cache_hits: int = 0

    @property
    def client(self):
        """The async API client for the currently running event loop."""
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            self._client = self._client_factory()
            self._client_loop = loop
        return self._client

    async def _get_session(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        if (
            self._session is None
            or self._session.closed
            or self._session_loop is not loop
        ):
            self._session = aiohttp.ClientSession()
            self._session_loop = loop
        return self._session

    async def close(self):
        if (
            self._session
            and not self._session.closed
            and self._session_loop is asyncio.get_running_loop()
        ):
            await self._session.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def generate(
        self,
        item: GenerationItem,
        cancel_event: asyncio.Event | None = None,
        max_retries: int = 3,
    ):
        extra_body = dict(self.extra_body)
        messages, extra_body = await self._format_inputs(extra_body, item)

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            buffer = ""
            # Snapshot stats so we can roll back on failure
            prompt_tokens_before = self.prompt_tokens
            completion_tokens_before = self.completion_tokens
            cached_tokens_before = self.cached_tokens
            num_generation_calls_before = self.num_generation_calls

            stream = await self.client.chat.completions.create(
                model=self.model_name_or_path,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
                extra_body=extra_body,
                max_tokens=int(os.getenv(MAX_TOKENS_KEY, DEFAULT_MAX_TOKENS)),
            )
            self.num_generation_calls += 1

            try:
                async for chunk in stream:
                    if cancel_event and cancel_event.is_set():
                        return GenerationResult(
                            item.identifier, buffer, completed=False
                        )

                    if chunk.choices and chunk.choices[0].delta.content:
                        buffer += chunk.choices[0].delta.content

                    if hasattr(chunk, "usage") and chunk.usage is not None:
                        self.prompt_tokens += chunk.usage.prompt_tokens
                        self.completion_tokens += chunk.usage.completion_tokens
                        if chunk.usage.prompt_tokens_details is not None:
                            self.cached_tokens += (
                                chunk.usage.prompt_tokens_details.cached_tokens
                            )

            except Exception as exc:
                # Roll back counters so a failed attempt isn't counted
                self.prompt_tokens = prompt_tokens_before
                self.completion_tokens = completion_tokens_before
                self.cached_tokens = cached_tokens_before
                self.num_generation_calls = num_generation_calls_before
                last_exc = exc
                if attempt < max_retries - 1:
                    wait = 2**attempt
                    logger.warning(
                        Color.warning(
                            f"Generation failed (attempt {attempt + 1}/{max_retries}), retrying in {wait}s: {exc}"
                        )
                    )
                    await asyncio.sleep(wait)
                continue
            finally:
                await stream.close()

            add_to_global_history(
                f"[USER]{item.prompt}[/USER]\n\n[ASSISTANT]{buffer}[/ASSISTANT]"
            )
            return GenerationResult(item.identifier, buffer, completed=True)

        raise last_exc

    def _create_key(
        self, *args, funcs: Sequence[Callable] | None = None, **kwargs
    ) -> str:
        """Generates a hash to use in diskcache Cache.
        This way, we don't need to send our prompts to the same Model
        if our context of Model + args + kwargs is the same.

        Returns:
            md5 hash used as key in diskcache
        """
        hasher = hashlib.md5()
        params_str = ""
        if len(kwargs) > 0:
            params_str += str(sorted([(k, str(v)) for k, v in kwargs.items()]))
        if len(args) > 0:
            params_str += str([arg for arg in args])
        if funcs:
            params_str += "\n".join([dedent(inspect.getsource(func)) for func in funcs])
        combined_str = "{}||{}".format(
            f"{self.model_name_or_path}||{type(self)}",
            params_str,
        ).encode()
        hasher.update(combined_str)
        return hasher.hexdigest()

    def check_cache(
        self, *args, funcs: Sequence[Callable] | None = None, **kwargs
    ) -> Tuple[Any, str]:
        response: dict[str, str] = None  # type: ignore
        key: str = self._create_key(funcs=funcs, *args, **kwargs)
        if key in self.cache:
            self.num_cache_hits += 1
            logger.debug(
                Color.model_or_data_update(
                    f"Using model cache ({self.num_cache_hits})..."
                )
            )
            response = self.cache.get(key)  # type: ignore
        return (response, key)

    def reset_stats(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.num_generation_calls = 0
        self.num_cache_hits = 0
