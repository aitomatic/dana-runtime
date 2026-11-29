"""
Native message types for provider-agnostic LLM conversation representation.

Provides NativeMessageRole, NativeToolCall, NativeMessage dataclasses and
the metadata key constants used for compressed context storage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import Any, Literal

from dana.common.llm.types import LLMMessage


# Type alias for native message roles
NativeMessageRole = Literal["user", "assistant", "system", "tool"]

# Metadata keys for compressed context storage
COMPRESSED_CONTEXT_KEY = "compressed_context"
COMPRESSION_TIMESTAMP_KEY = "compression_timestamp"
COMPRESSED_ENTRIES_COUNT_KEY = "compressed_entries_count"

# Internal backlink to the source timeline entry. Compaction uses it to preserve
# retained message objects even when a leading summary shifts their positions.
# Serialization strips this backlink; hydration reconstructs it from the paired
# entries and native messages. It is never a provider or persisted field.
NATIVE_SOURCE_ENTRY_KEY = "_native_source_entry"


@dataclass
class NativeToolCall:
    """
    Represents a tool/function call made by the assistant.

    This is a provider-agnostic representation of tool calls that can be
    converted to provider-specific formats (OpenAI, Anthropic, etc.).

    Attributes:
        id: Unique identifier for this tool call (used to link with tool results)
        name: Name of the tool/function being called
        arguments: JSON-serializable arguments passed to the tool
        thought_signature: Opaque base64 provider state (Gemini) that must be
            sent back with this call on the next request; None for other providers
    """

    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary for JSON persistence."""
        result: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
        }
        if self.thought_signature:
            result["thought_signature"] = self.thought_signature
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeToolCall:
        """Decode canonical, runtime, or provider function-call dictionaries."""
        function = data.get("function")
        if isinstance(function, dict):
            name = function["name"]
            arguments = data.get("arguments", function.get("arguments", {}))
        else:
            name = function if isinstance(function, str) else data["name"]
            arguments = data.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"raw": arguments}
        signature = data.get("thought_signature")
        return cls(
            id=data["id"] if "id" in data else data["tool_call_id"],
            name=name,
            arguments=arguments or {},
            thought_signature=signature if isinstance(signature, str) and signature else None,
        )


@dataclass
class NativeMessage:
    """
    Provider-agnostic message format for LLM conversations.

    This dataclass represents a single message in a conversation that can be
    converted to any LLM provider's format (OpenAI, Anthropic, etc.). It stores
    messages in a normalized structure that preserves all necessary information
    for tool calling workflows.

    Attributes:
        role: Message role - 'user', 'assistant', 'system', or 'tool'
        content: The text content of the message
        tool_calls: For assistant messages, list of tool invocations made
        tool_call_id: For tool messages, the ID linking this result to its call
        metadata: Additional provider-agnostic metadata
        timestamp: When this message was created

    Usage:
        # User message
        user_msg = NativeMessage(role="user", content="Hello!")

        # Assistant message with tool call
        assistant_msg = NativeMessage(
            role="assistant",
            content="Let me check that for you.",
            tool_calls=[NativeToolCall(id="call_123", name="search", arguments={"q": "test"})]
        )

        # Tool result
        tool_msg = NativeMessage(
            role="tool",
            content='{"results": [...]}',
            tool_call_id="call_123"
        )
    """

    role: NativeMessageRole
    content: str | list[dict]
    tool_calls: list[NativeToolCall] | None = None
    tool_call_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def __post_init__(self) -> None:
        """Validate message consistency after initialization."""
        # Validate role
        valid_roles = {"user", "assistant", "system", "tool"}
        if self.role not in valid_roles:
            raise ValueError(f"Invalid role '{self.role}'. Must be one of: {valid_roles}")

        # tool_calls should only be on assistant messages
        if self.tool_calls and self.role != "assistant":
            raise ValueError("tool_calls can only be set on assistant messages")

        # tool_call_id should only be on tool messages
        if self.tool_call_id and self.role != "tool":
            raise ValueError("tool_call_id can only be set on tool messages")

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize message to dictionary for JSON persistence.

        Returns:
            JSON-serializable dictionary representation
        """
        result: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }

        if self.tool_calls:
            result["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]

        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id

        if self.metadata:
            if NATIVE_SOURCE_ENTRY_KEY in self.metadata:
                # Internal backlink, not a provider/persisted field: drop it so
                # snapshots stay JSON-serializable and a reload re-tags cleanly.
                persisted_metadata = {key: value for key, value in self.metadata.items() if key != NATIVE_SOURCE_ENTRY_KEY}
                if persisted_metadata:
                    result["metadata"] = persisted_metadata
            else:
                result["metadata"] = self.metadata

        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeMessage:
        """
        Deserialize message from dictionary.

        Args:
            data: Dictionary representation of the message

        Returns:
            NativeMessage instance
        """
        tool_calls = None
        if "tool_calls" in data and data["tool_calls"]:
            tool_calls = [NativeToolCall.from_dict(tc) for tc in data["tool_calls"]]

        timestamp = datetime.now()
        if "timestamp" in data:
            timestamp = datetime.fromisoformat(data["timestamp"])

        return cls(
            role=data["role"],
            content=data.get("content", ""),
            tool_calls=tool_calls,
            tool_call_id=data.get("tool_call_id"),
            # A copy, never the caller's dict: the serializer writes its internal
            # ``NATIVE_SOURCE_ENTRY_KEY`` backlink (a TimelineEntry object) into this
            # mapping, and installing that into the caller's decoded payload would
            # make a later ``json.dumps`` of their data fail (I15).
            metadata=dict(data.get("metadata") or {}),
            timestamp=timestamp,
        )

    def to_llm_message(self) -> LLMMessage:
        """
        Convert to LLMMessage for use with existing LLM infrastructure.

        Returns:
            LLMMessage instance
        """
        # Convert NativeToolCall to the format expected by LLMMessage
        tool_calls_for_llm = None
        if self.tool_calls:
            tool_calls_for_llm = [tc.to_dict() for tc in self.tool_calls]

        # Propagate reasoning-replay metadata so the provider can splice
        # raw items back into Responses API input[]. Without this, replay
        # silently breaks for the CompressedTimeline path (which routes
        # through NativeMessage instead of Timeline.to_llm_messages directly).
        meta = self.metadata or {}
        return LLMMessage(
            role=self.role,
            content=self.content,
            tool_calls=tool_calls_for_llm,
            tool_call_id=self.tool_call_id,
            reasoning_items=meta.get("reasoning_items"),
            reasoning_fingerprint=meta.get("fingerprint"),
            response_id=meta.get("response_id"),
        )
