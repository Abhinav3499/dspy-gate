from collections.abc import Callable
import time
from typing import Any

import dspy
from dspy import lm15
import pytest


@pytest.fixture(autouse=True)
def _disable_dspy_caches():
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    yield


def format_fields(**fields: Any) -> str:
    return "\n".join(f"<{name}>{value}</{name}>" for name, value in fields.items())


def request_to_text(request: lm15.Request) -> str:
    parts: list[str] = []
    if request.system:
        parts.append(request.system)
    for message in request.messages:
        for part in message.parts:
            text = getattr(part, "text", None)
            if text:
                parts.append(text)
    return "\n".join(parts)


class _FakeEngine:
    def __init__(self, owner: "FakeLM") -> None:
        self._owner = owner

    def complete(self, request: lm15.Request) -> lm15.Response:
        if self._owner.delay_s > 0:
            time.sleep(self._owner.delay_s)

        text = request_to_text(request)
        self._owner.prompts.append(text)
        reply = self._owner.responder(request, text)
        if isinstance(reply, Exception):
            raise reply

        usage = None
        if self._owner.input_tokens is not None and self._owner.output_tokens is not None:
            usage = lm15.Usage(
                input_tokens=self._owner.input_tokens,
                output_tokens=self._owner.output_tokens,
                total_tokens=self._owner.input_tokens + self._owner.output_tokens,
            )

        return lm15.Response(
            id=f"fake-{len(self._owner.prompts)}",
            model=self._owner.model,
            message=lm15.Message(role="assistant", parts=(lm15.TextPart(text=reply),)),
            finish_reason="stop",
            usage=usage,
        )


class FakeLM(dspy.BaseLM):
    """Deterministic BaseLM backed by DSPy 3.5's lm15 Engine contract."""

    def __init__(
        self,
        responder: Callable[[lm15.Request, str], str | Exception],
        *,
        model: str = "openai/gpt-4o-mini",
        input_tokens: int | None = 100,
        output_tokens: int | None = 20,
        delay_s: float = 0.0,
        cache: bool = False,
    ) -> None:
        self.responder = responder
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.delay_s = delay_s
        self.prompts: list[str] = []
        super().__init__(model=model, cache=cache, engine=_FakeEngine(self))
