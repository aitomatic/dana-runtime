"""Gemini thought signatures survive a native tool loop.

Gemini 3.x attaches an opaque ``thought_signature`` to each ``functionCall`` part
and rejects the next request (400 INVALID_ARGUMENT) unless the same bytes come
back on that part. The signature has to ride the tool-call dict through
response parsing, the timeline's JSON persistence and the next
``prepare_messages`` call. These tests use real ``google.genai`` types so a
dropped field cannot hide behind a mock attribute.
"""

import json
from unittest.mock import AsyncMock, patch

from google.genai import types as genai_types
import pytest

from dana.common.llm.types import LLMMessage
from dana.core.agent.star_agent_streaming import stream_tool_call_to_native
from dana.core.llm.response_parser import _to_tool_call_dicts
from dana.core.timeline.compressed_timeline import CompressedTimeline
from dana.core.timeline.native_message import NativeToolCall
from dana.core.timeline.timeline import Timeline, TimelineEntry, TimelineEntryType


SIGNATURE = b"\x00opaque-signature\xff"


@pytest.fixture
def provider():
    with patch("dana.common.llm.providers.gemini.genai"):
        from dana.common.llm.providers.gemini import GeminiProvider

        return GeminiProvider(api_key="test-key", model="gemini-3.1-flash-lite")


def _call_part(name, args, signature=None):
    return genai_types.Part(
        function_call=genai_types.FunctionCall(name=name, args=args),
        thought_signature=signature,
    )


def _response(parts):
    return genai_types.GenerateContentResponse(
        candidates=[genai_types.Candidate(content=genai_types.Content(role="model", parts=parts), finish_reason="STOP")]
    )


async def _stream(chunks):
    for chunk in chunks:
        yield chunk


def _replayed_call_parts(provider, tool_calls):
    """Run the second turn's history through prepare_messages; return the model's call parts."""
    messages = [
        LLMMessage(role="user", content="Is ETCH-01 up?"),
        LLMMessage(role="assistant", content="", tool_calls=tool_calls),
        LLMMessage(role="tool", content=json.dumps({"state": "UP"}), tool_call_id=tool_calls[0]["tool_call_id"]),
    ]
    _, contents = provider.prepare_messages(messages)
    model_turns = [c for c in contents if c.role == "model"]
    assert len(model_turns) == 1
    return model_turns[0].parts


@pytest.mark.asyncio
async def test_chat_signature_is_sent_back_on_the_next_request(provider):
    provider.client.aio.models.generate_content = AsyncMock(
        return_value=_response([_call_part("get_tool_status", {"tool_id": "ETCH-01"}, SIGNATURE)])
    )

    response = await provider.chat([LLMMessage(role="user", content="Is ETCH-01 up?")])
    tool_calls = _to_tool_call_dicts(response.tool_calls)

    parts = _replayed_call_parts(provider, tool_calls)
    assert parts[0].function_call.name == "get_tool_status"
    assert parts[0].thought_signature == SIGNATURE


@pytest.mark.asyncio
async def test_signature_survives_timeline_json_persistence(provider):
    provider.client.aio.models.generate_content = AsyncMock(
        return_value=_response([_call_part("get_tool_status", {"tool_id": "ETCH-01"}, SIGNATURE)])
    )
    response = await provider.chat([LLMMessage(role="user", content="Is ETCH-01 up?")])
    entry = TimelineEntry(
        entry_type=TimelineEntryType.TOOL_CALL,
        content="",
        tool_calls=_to_tool_call_dicts(response.tool_calls),
    )

    restored = TimelineEntry.from_dict(json.loads(json.dumps(entry.to_dict())))
    timeline = Timeline(max_context_tokens=128000)
    timeline.add_entry(restored)
    replayed = [m for m in timeline.to_llm_messages() if m.tool_calls]

    _, contents = provider.prepare_messages(replayed)
    call_parts = [p for p in contents[0].parts if p.function_call]
    assert [p.thought_signature for p in call_parts] == [SIGNATURE]


@pytest.mark.asyncio
async def test_stream_signature_is_sent_back_on_the_next_request(provider):
    chunk = _response([_call_part("get_tool_status", {"tool_id": "ETCH-01"}, SIGNATURE)])
    provider.client.aio.models.generate_content_stream = AsyncMock(return_value=_stream([chunk]))

    streamed = [c.tool_call async for c in provider.stream([LLMMessage(role="user", content="Is ETCH-01 up?")]) if c.type == "tool_use"]
    tool_calls = _to_tool_call_dicts([stream_tool_call_to_native(tc) for tc in streamed])

    parts = _replayed_call_parts(provider, tool_calls)
    assert parts[0].thought_signature == SIGNATURE


@pytest.mark.asyncio
async def test_parallel_calls_keep_the_signature_on_the_first_part_only(provider):
    provider.client.aio.models.generate_content = AsyncMock(
        return_value=_response(
            [
                _call_part("get_tool_status", {"tool_id": "ETCH-01"}, SIGNATURE),
                _call_part("get_tool_status", {"tool_id": "ETCH-02"}),
            ]
        )
    )

    response = await provider.chat([LLMMessage(role="user", content="Are both etchers up?")])
    parts = _replayed_call_parts(provider, _to_tool_call_dicts(response.tool_calls))

    assert [p.thought_signature for p in parts] == [SIGNATURE, None]


@pytest.mark.asyncio
async def test_call_without_signature_adds_nothing(provider):
    provider.client.aio.models.generate_content = AsyncMock(return_value=_response([_call_part("get_tool_status", {"tool_id": "ETCH-01"})]))

    response = await provider.chat([LLMMessage(role="user", content="Is ETCH-01 up?")])
    tool_calls = _to_tool_call_dicts(response.tool_calls)

    assert "thought_signature" not in tool_calls[0]
    assert _replayed_call_parts(provider, tool_calls)[0].thought_signature is None


async def _signed_tool_call_dicts(provider):
    provider.client.aio.models.generate_content = AsyncMock(
        return_value=_response([_call_part("get_tool_status", {"tool_id": "ETCH-01"}, SIGNATURE)])
    )
    response = await provider.chat([LLMMessage(role="user", content="Is ETCH-01 up?")])
    return _to_tool_call_dicts(response.tool_calls)


@pytest.mark.asyncio
async def test_signature_survives_the_compressed_timeline_agents_prompt_from(provider):
    """STARAgent builds its prompt from a CompressedTimeline, which re-encodes calls as NativeToolCall."""
    tool_calls = await _signed_tool_call_dicts(provider)
    timeline = CompressedTimeline()
    timeline.add_entry(TimelineEntry(entry_type=TimelineEntryType.USER_MESSAGE, content="Is ETCH-01 up?"))
    timeline.add_entry(TimelineEntry(entry_type=TimelineEntryType.TOOL_CALL, content="", tool_calls=tool_calls))
    timeline.add_entry(
        TimelineEntry(
            entry_type=TimelineEntryType.RESOURCE_RESULT,
            content=json.dumps({"state": "UP"}),
            tool_call_id=tool_calls[0]["tool_call_id"],
        )
    )

    _, contents = provider.prepare_messages(timeline.to_llm_messages())

    call_parts = [p for c in contents if c.role == "model" for p in c.parts if p.function_call]
    assert [p.thought_signature for p in call_parts] == [SIGNATURE]


def test_native_tool_call_round_trip_keeps_the_signature():
    encoded = "AG9wYXF1ZQ=="
    call = NativeToolCall.from_dict({"tool_call_id": "c1", "function": "get_tool_status", "arguments": {}, "thought_signature": encoded})

    assert NativeToolCall.from_dict(json.loads(json.dumps(call.to_dict()))).thought_signature == encoded
    assert "thought_signature" not in NativeToolCall(id="c2", name="t", arguments={}).to_dict()
