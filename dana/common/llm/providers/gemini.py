"""
Gemini Provider Implementation

Uses the google-genai SDK async client for Google Gemini models.
"""

import base64
import json
import uuid

from google import genai
from google.genai import types as genai_types
import httpx
import structlog

from ...config import config_manager
from ..types import (
    EmbeddingNotSupportedError,
    EmbeddingResponse,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    LLMStreamChunk,
    LLMTimeoutError,
    is_multimodal_content,
    unsupported_placeholder,
)
from ._stream_teardown import close_stream


logger = structlog.get_logger()


def _canonical_to_gemini_part(block: dict) -> genai_types.Part:
    """Convert a canonical path-based media block to a Gemini Part.

    Reads raw bytes directly from file — no base64 round-trip.
    Raises FileNotFoundError if the file no longer exists.
    """
    from pathlib import Path

    file_path = Path(block["path"])
    if not file_path.is_file():
        raise FileNotFoundError(f"Media file not found: {block['path']}")
    raw_bytes = file_path.read_bytes()
    media_type = block.get("media_type", "application/octet-stream")
    return genai_types.Part.from_bytes(data=raw_bytes, mime_type=media_type)


def _encode_thought_signature(part) -> str | None:
    """Return a Part's thought signature as base64 text, or None when it has none.

    Gemini 3.x attaches an opaque signature to each functionCall part and rejects
    the next request unless the same bytes come back on that part. Tool-call dicts
    are persisted as JSON in the timeline, so the bytes travel as base64.
    """
    signature = getattr(part, "thought_signature", None)
    if isinstance(signature, bytes) and signature:
        return base64.b64encode(signature).decode("ascii")
    return None


def _decode_thought_signature(value) -> bytes | None:
    return base64.b64decode(value) if isinstance(value, str) and value else None


class GeminiProvider(LLMProvider):
    """Google Gemini provider using the google-genai SDK."""

    @property
    def supports_native_tools(self) -> bool:
        return True

    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash"):
        self.model = model

        if api_key:
            self.api_key = api_key
        else:
            self.api_key = config_manager.get_provider_api_key("gemini")

        if not self.api_key:
            raise ValueError("Gemini API key not found. Set GEMINI_API_KEY environment variable.")

        # google-genai SDK bug: HttpOptions(timeout=N) divides N by 1000 for async httpx client.
        # Multiply by 1000 to compensate, so 360 seconds → 360000 → actual 360s timeout.
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=genai_types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_SECONDS * 1000),
        )

        # Embedding support
        provider_config = config_manager.get_provider_config("gemini")
        self.embedding_model = (provider_config.get("default_embedding_model") if provider_config else None) or "gemini-embedding-001"

    def convert_multimodal_content(self, blocks: list[dict]) -> list:
        """Convert canonical blocks to Gemini Part objects."""
        parts: list = []
        for block in blocks:
            btype = block.get("type", "text")
            if btype == "text":
                parts.append(genai_types.Part(text=block.get("text", "")))
            elif btype in ("image", "document"):
                if getattr(self, "supports_vision", True):
                    parts.append(_canonical_to_gemini_part(block))
                else:
                    parts.append(genai_types.Part(text=unsupported_placeholder(block)["text"]))
            elif btype == "audio":
                if getattr(self, "supports_audio", True):
                    parts.append(_canonical_to_gemini_part(block))
                else:
                    parts.append(genai_types.Part(text=unsupported_placeholder(block)["text"]))
            elif btype == "video":
                if getattr(self, "supports_video", True):
                    parts.append(_canonical_to_gemini_part(block))
                else:
                    parts.append(genai_types.Part(text=unsupported_placeholder(block)["text"]))
            else:
                parts.append(genai_types.Part(text=str(block)))
        return parts

    def prepare_messages(self, messages: list[LLMMessage]) -> tuple[str | None, list[genai_types.Content]]:
        """Convert LLMMessage[] to Gemini API format.

        Returns: (system_instruction, contents)
        """
        system_parts: list[str] = []
        contents: list[genai_types.Content] = []

        for msg in messages:
            safe_content = msg.content if msg.content is not None else ""

            if msg.role == "system":
                system_parts.append(safe_content if isinstance(safe_content, str) else json.dumps(safe_content))

            elif msg.role == "user":
                if isinstance(msg.content, list) and is_multimodal_content(msg.content):
                    parts = self.convert_multimodal_content(msg.content)
                    contents.append(genai_types.Content(role="user", parts=parts))
                else:
                    text = safe_content if isinstance(safe_content, str) else json.dumps(safe_content)
                    contents.append(genai_types.Content(role="user", parts=[genai_types.Part(text=text)]))

            elif msg.role == "assistant":
                parts: list[genai_types.Part] = []
                if safe_content:
                    text = safe_content if isinstance(safe_content, str) else json.dumps(safe_content)
                    parts.append(genai_types.Part(text=text))
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        tc_name = tc.get("function") or tc.get("name", "")
                        tc_args = tc.get("arguments", {})
                        if isinstance(tc_args, str):
                            try:
                                tc_args = json.loads(tc_args)
                            except json.JSONDecodeError:
                                tc_args = {}
                        parts.append(
                            genai_types.Part(
                                function_call=genai_types.FunctionCall(
                                    name=tc_name,
                                    args=tc_args,
                                ),
                                thought_signature=_decode_thought_signature(tc.get("thought_signature")),
                            )
                        )
                if parts:
                    contents.append(genai_types.Content(role="model", parts=parts))

            elif msg.role == "tool":
                tc_name = self._find_tool_call_name(messages, msg.tool_call_id)
                try:
                    result_data = json.loads(safe_content) if isinstance(safe_content, str) else safe_content
                except (json.JSONDecodeError, TypeError):
                    result_data = {"result": safe_content}
                if not isinstance(result_data, dict):
                    result_data = {"result": result_data}

                contents.append(
                    genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part(
                                function_response=genai_types.FunctionResponse(
                                    name=tc_name or "unknown_tool",
                                    response=result_data,
                                )
                            )
                        ],
                    )
                )

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    def prepare_tools(self, tools: list) -> list[genai_types.Tool]:
        """Convert OpenAI-style tool defs or MethodSignature to Gemini function_declarations."""
        declarations = []
        for tool in tools:
            if isinstance(tool, dict):
                func = tool.get("function", tool)
                declarations.append(
                    genai_types.FunctionDeclaration(
                        name=func.get("name", ""),
                        description=func.get("description", ""),
                        parameters=func.get("parameters"),
                    )
                )
            else:
                params = {"type": "object", "properties": {}, "required": []}
                for p in tool.parameters:
                    prop = {"type": p.type if hasattr(p, "type") else "string"}
                    if p.description:
                        prop["description"] = p.description
                    params["properties"][p.name] = prop
                    if not p.has_default:
                        params["required"].append(p.name)
                declarations.append(
                    genai_types.FunctionDeclaration(
                        name=tool.name,
                        description=tool.description,
                        parameters=params,
                    )
                )
        return [genai_types.Tool(function_declarations=declarations)]

    async def chat(self, messages: list[LLMMessage], tools: list | None = None, **kwargs) -> LLMResponse:
        """Send messages to Gemini and get a response."""
        try:
            system_instruction, contents = self.prepare_messages(messages)

            config = self._build_generate_config(system_instruction, tools, kwargs)

            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )

            content = ""
            tool_calls = None

            if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
                for part in response.candidates[0].content.parts:
                    if part.text:
                        content += part.text
                    elif part.function_call:
                        if tool_calls is None:
                            tool_calls = []
                        tool_calls.append(self._part_to_tool_call(part.function_call, _encode_thought_signature(part)))

            usage = self._usage_dict(response.usage_metadata)

            finish_reason = self._candidate_finish_reason(response)

            # Gemini silently truncates over-budget prompts via MAX_TOKENS finish
            # reason — there is no SDK PTL error. Best-effort WARNING log only;
            # reactive_compact cannot run here (indistinguishable from output-limit
            # truncation). Ops must tune DANA_COMPACT_TRIGGER_TOKENS conservatively.
            if finish_reason and "MAX_TOKENS" in finish_reason:
                logger.warning(
                    "gemini_max_tokens_finish",
                    model=self.model,
                    note="may indicate context-window overflow; tune DANA_COMPACT_TRIGGER_TOKENS",
                )

            return LLMResponse(
                content=content,
                model=self.model,
                usage=usage,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
            )

        except httpx.TimeoutException as e:
            raise LLMTimeoutError(f"Gemini API timeout: {e}") from e
        except Exception as e:
            logger.error("Gemini API error", error=str(e))
            raise

    async def stream(self, messages: list[LLMMessage], tools: list | None = None, **kwargs):
        """Stream LLMStreamChunk from Gemini.

        Request controls mirror :meth:`chat`: same ``GenerateContentConfig`` build
        for temperature, output token ceiling and tools, so a caller policy cannot
        reach the wire on one path and be dropped on the other.

        Emits a terminal ``response`` carrier carrying the real usage counters, the
        model version and the provider's finish reason (including MAX_TOKENS, which
        the non-streaming path already warns about). Without it a streamed turn had
        no usage/cache accounting at all and a truncated response was
        indistinguishable from a complete one.
        """
        stream = None
        try:
            system_instruction, contents = self.prepare_messages(messages)

            config = self._build_generate_config(system_instruction, tools, kwargs)

            stream = await self.client.aio.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=config,
            )
            text_parts: list[str] = []
            tool_calls: list = []
            usage_metadata = None
            finish_reason: str | None = None
            model_version: str | None = None

            async for chunk in stream:
                if getattr(chunk, "usage_metadata", None):
                    usage_metadata = chunk.usage_metadata
                if getattr(chunk, "model_version", None):
                    model_version = chunk.model_version
                if not chunk.candidates or not chunk.candidates[0].content or not chunk.candidates[0].content.parts:
                    candidate_finish = self._candidate_finish_reason(chunk)
                    if candidate_finish:
                        finish_reason = candidate_finish
                    continue

                if self._candidate_finish_reason(chunk):
                    finish_reason = self._candidate_finish_reason(chunk)

                for part in chunk.candidates[0].content.parts:
                    if part.text:
                        text_parts.append(part.text)
                        yield LLMStreamChunk(type="text_delta", content=part.text)
                    elif part.function_call:
                        tool_call = {
                            "id": str(uuid.uuid4()),
                            "name": part.function_call.name,
                            "input": dict(part.function_call.args) if part.function_call.args else {},
                        }
                        signature = _encode_thought_signature(part)
                        if signature:
                            tool_call["thought_signature"] = signature
                        tool_calls.append(tool_call)
                        yield LLMStreamChunk(type="tool_use", tool_call=tool_call)

            # Same fabrication guard as the OpenAI-compatible path: only report a
            # terminal when the provider reported a finish reason or usage counters.
            if finish_reason is not None or usage_metadata is not None:
                yield LLMStreamChunk(
                    type="response",
                    response=LLMResponse(
                        content="".join(text_parts),
                        model=model_version or self.model,
                        usage=self._usage_dict(usage_metadata),
                        finish_reason=finish_reason,
                        tool_calls=tool_calls or None,
                    ),
                )

        except httpx.TimeoutException as e:
            raise LLMTimeoutError(f"Gemini stream timeout: {e}") from e
        except Exception as e:
            logger.error("Gemini stream error", error=str(e))
            raise
        finally:
            # A plain ``async for`` never closes an abandoned SDK stream, so a
            # consumer that stops early (cancellation, host-side break, mid-stream
            # error) would leave the HTTP response open until GC. Same explicit
            # release as the OpenAI-compatible path; best-effort, because teardown
            # must not mask the real result of the turn.
            if stream is not None:
                await close_stream(stream)

    def _build_generate_config(self, system_instruction, tools, kwargs: dict):
        """Build the GenerateContentConfig shared by chat() and stream().

        One assembly point keeps the two paths from drifting: a control added here
        reaches both, and an unsupported control is dropped identically in both.
        ``timeout`` is the caller's remaining logical-request budget, passed as the
        per-request HttpOptions timeout (same *1000 compensation as the client
        default, see ``__init__``) so the budget bounds the awaited call itself.
        """
        config = genai_types.GenerateContentConfig()
        if system_instruction:
            config.system_instruction = system_instruction
        if "temperature" in kwargs:
            config.temperature = kwargs["temperature"]
        if "max_tokens" in kwargs:
            config.max_output_tokens = kwargs["max_tokens"]
        if kwargs.get("timeout"):
            config.http_options = genai_types.HttpOptions(timeout=int(kwargs["timeout"] * 1000))
        if tools:
            config.tools = self.prepare_tools(tools)
        return config

    @staticmethod
    def _candidate_finish_reason(chunk) -> str | None:
        """Read the finish reason's wire value from a response or streaming chunk."""
        candidates = getattr(chunk, "candidates", None)
        if not candidates:
            return None
        fr = getattr(candidates[0], "finish_reason", None)
        return str(getattr(fr, "value", fr)) if fr else None

    @staticmethod
    def _usage_dict(usage_metadata) -> dict[str, int] | None:
        """Map Gemini usage metadata onto the shared usage shape."""
        if not usage_metadata:
            return None
        return {
            "prompt_tokens": usage_metadata.prompt_token_count or 0,
            "completion_tokens": usage_metadata.candidates_token_count or 0,
            "total_tokens": usage_metadata.total_token_count or 0,
        }

    # --- Embedding methods ---

    @property
    def supports_embeddings(self) -> bool:
        return self.embedding_model is not None

    async def embed(self, text: str, model: str | None = None, **kwargs) -> EmbeddingResponse:
        """Generate embedding for a single text."""
        return await self.embed_batch([text], model=model, **kwargs)

    async def embed_batch(self, texts: list[str], model: str | None = None, **kwargs) -> EmbeddingResponse:
        """Generate embeddings for multiple texts using Gemini embedding API."""
        if not self.supports_embeddings:
            raise EmbeddingNotSupportedError(f"{self.__class__.__name__} does not support embeddings.")

        embed_model = model or self.embedding_model or "text-embedding-004"
        try:
            # google-genai SDK: embed_content accepts a list of texts
            response = await self.client.aio.models.embed_content(
                model=embed_model,
                contents=texts,
            )
            embeddings = [list(emb.values) for emb in (response.embeddings or []) if emb.values]
            dimensions = len(embeddings[0]) if embeddings else 0
            return EmbeddingResponse(
                embeddings=embeddings,
                model=embed_model,
                usage=None,  # Gemini embed API doesn't return token usage
                dimensions=dimensions,
            )
        except Exception as e:
            logger.error("Gemini embedding API error", error=str(e), model=embed_model)
            raise

    @staticmethod
    def _find_tool_call_name(messages: list[LLMMessage], tool_call_id: str | None) -> str:
        """Look back through messages to find the tool name for a given tool_call_id."""
        if not tool_call_id:
            return ""
        for prev in messages:
            if prev.role == "assistant" and prev.tool_calls:
                for tc in prev.tool_calls:
                    tc_id = tc.get("tool_call_id") or tc.get("id", "")
                    if tc_id == tool_call_id:
                        return tc.get("function") or tc.get("name", "")
        return ""

    @staticmethod
    def _part_to_tool_call(function_call, thought_signature: str | None = None):
        """Convert a Gemini FunctionCall part to an object compatible with LLMResponse.

        Returns an object with .id and .function.name/.function.arguments attributes,
        matching the OpenAI SDK ToolCall shape that consumers expect, plus the
        part's base64 ``thought_signature`` for replay on the next request.
        """
        return type(
            "ToolCall",
            (),
            {
                "id": str(uuid.uuid4()),
                "thought_signature": thought_signature,
                "function": type(
                    "Function",
                    (),
                    {
                        "name": function_call.name,
                        "arguments": json.dumps(function_call.args) if function_call.args else "{}",
                    },
                )(),
            },
        )()
