from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from llm_agent_eval_kit.errors import ConfigError
from llm_agent_eval_kit.schema import CallableTargetConfig, HttpTargetConfig
from llm_agent_eval_kit.targets.callable import CallableTarget, resolve_ref
from llm_agent_eval_kit.targets.http import HttpTarget, extract_path, render_body, safe_url


def callable_target(ref: str) -> CallableTarget:
    return CallableTarget(CallableTargetConfig(type="callable", ref=ref))


# --------------------------------------------------------------------------- callable


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("fake_agent:echo", "echo: hi"),
        ("fake_agent:async_echo", "async: hi"),
        ("fake_agent:bot", "bot: hi"),
        ("fake_agent:as_dict", '{"answer": "hi", "n": 1}'),
    ],
)
def test_callable_outputs(agent_module: str, ref: str, expected: str) -> None:
    result = asyncio.run(callable_target(ref).invoke("hi"))
    assert result.error is None
    assert result.output == expected
    assert result.latency_ms >= 0


def test_callable_exception_is_captured(agent_module: str) -> None:
    result = asyncio.run(callable_target("fake_agent:boom").invoke("hi"))
    assert result.output is None
    assert result.error == "RuntimeError: agent exploded"


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ("missing_module_xyz:fn", "cannot import module"),
        ("fake_agent:nope", "has no attribute"),
    ],
)
def test_bad_refs(agent_module: str, ref: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        resolve_ref(ref)


def test_non_callable_ref(agent_module: str) -> None:
    with pytest.raises(ConfigError, match="not callable"):
        resolve_ref("fake_agent:asyncio.sleep.__name__")


# --------------------------------------------------------------------------- http helpers


def test_render_body_keeps_dict_inputs_and_formats_strings() -> None:
    template = {"input": "{{input}}", "nested": [{"q": "Q: {{input}}"}], "n": 1}
    assert render_body(template, "hi") == {"input": "hi", "nested": [{"q": "Q: hi"}], "n": 1}
    as_dict = render_body(template, {"a": 1})
    assert as_dict["input"] == {"a": 1}
    assert as_dict["nested"][0]["q"] == 'Q: {"a": 1}'


def test_extract_path() -> None:
    data = {"choices": [{"message": {"content": "yo"}}]}
    assert extract_path(data, "choices.0.message.content") == "yo"
    with pytest.raises(KeyError, match="key 'missing'"):
        extract_path(data, "choices.0.missing")
    with pytest.raises(KeyError, match="no list index '5'"):
        extract_path(data, "choices.5")


def test_safe_url_drops_query_and_credentials() -> None:
    assert safe_url("https://user:pw@api.example:8443/v1/chat?key=abc") == (
        "https://api.example:8443/v1/chat"
    )


# --------------------------------------------------------------------------- http target


def make_http(handler: Any, **overrides: Any) -> tuple[HttpTarget, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        result: httpx.Response = handler(request, len(seen))
        return result

    config = HttpTargetConfig.model_validate(
        {
            "type": "http",
            "url": "https://agent.example/chat?api_key=querysecret",
            "headers": {"Authorization": "Bearer tok-abcdef123456", "X-Trace": "on"},
            "body": {"message": "{{input}}"},
            "output_path": "reply.text",
            "retry_backoff_s": 0,
            **overrides,
        }
    )
    return HttpTarget(config, transport=httpx.MockTransport(wrapped)), seen


def run(target: HttpTarget, value: Any = "hello") -> Any:
    async def go() -> Any:
        try:
            return await target.invoke(value)
        finally:
            await target.aclose()

    return asyncio.run(go())


def test_http_success_sends_body_and_headers() -> None:
    target, seen = make_http(
        lambda req, n: httpx.Response(200, json={"reply": {"text": "hi there"}})
    )
    result = run(target)
    assert result.error is None
    assert result.output == "hi there"
    assert json.loads(seen[0].content) == {"message": "hello"}
    assert seen[0].headers["authorization"] == "Bearer tok-abcdef123456"
    assert seen[0].method == "POST"


def test_http_retries_5xx_then_succeeds() -> None:
    target, seen = make_http(
        lambda req, n: (
            httpx.Response(503) if n == 1 else httpx.Response(200, json={"reply": {"text": "ok"}})
        ),
        retries=2,
    )
    result = run(target)
    assert result.output == "ok"
    assert len(seen) == 2


def test_http_5xx_exhausts_retries_and_hides_query() -> None:
    target, seen = make_http(lambda req, n: httpx.Response(500, text="internal"), retries=1)
    result = run(target)
    assert len(seen) == 2
    assert result.output is None
    assert result.error == "HTTP 500 from POST https://agent.example/chat: internal"
    assert "querysecret" not in result.error


def test_http_4xx_is_not_retried_and_secrets_are_redacted() -> None:
    target, seen = make_http(
        lambda req, n: httpx.Response(401, text="bad token tok-abcdef123456"), retries=3
    )
    result = run(target)
    assert len(seen) == 1
    assert "tok-abcdef123456" not in result.error
    assert "***" in result.error


def test_http_timeout() -> None:
    def handler(req: httpx.Request, n: int) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    target, seen = make_http(handler, retries=1, timeout_s=3)
    result = run(target)
    assert len(seen) == 2
    assert result.error == "timed out after 3s calling https://agent.example/chat"


def test_http_connection_error() -> None:
    def handler(req: httpx.Request, n: int) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    target, _ = make_http(handler, retries=0)
    assert "connection error" in run(target).error


def test_http_bad_json_and_missing_path() -> None:
    target, _ = make_http(lambda req, n: httpx.Response(200, text="<html>"))
    assert run(target).error == "response from https://agent.example/chat was not valid JSON"
    target, _ = make_http(lambda req, n: httpx.Response(200, json={"other": 1}))
    assert "key 'reply' not found" in run(target).error


def test_http_raw_text_output() -> None:
    target, _ = make_http(lambda req, n: httpx.Response(200, text="plain answer"), output_path=None)
    assert run(target).output == "plain answer"


def test_http_overall_timeout_covers_retries() -> None:
    target, _ = make_http(lambda req, n: httpx.Response(200), retries=2, timeout_s=10)
    assert target.overall_timeout_s >= 30
    asyncio.run(target.aclose())
