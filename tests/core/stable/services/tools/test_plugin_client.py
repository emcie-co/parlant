# Copyright 2026 Emcie Co Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
from datetime import datetime
from decimal import Decimal
import enum
import json
from typing import Annotated, Any, AsyncIterator, Mapping, Optional, cast
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.responses import PlainTextResponse
import httpx
from parlant.core.container import Container
from pydantic import BaseModel
from pytest import fixture, raises
import pytest

from parlant.core.loggers import StdoutLogger
from parlant.core.tools import (
    ToolContext,
    ToolError,
    ToolParameterOptions,
    ToolResult,
    ToolResultError,
    ToolOverlap,
    pick_narration,
)
from parlant.core.nlp.embedding import EmbeddingResult, NullEmbedder
from parlant.core.services.tools import plugins
from parlant.core.services.tools.plugins import PluginServer, tool
from parlant.core.agents import Agent, AgentId, AgentStore
from parlant.core.tracer import LocalTracer
from parlant.core.emission.event_buffer import EventBuffer, EventBufferFactory
from parlant.core.emissions import EventEmitter, EventEmitterFactory
from parlant.core.services.tools.plugins import PluginClient, _recompute_and_marshal_tool
from parlant.core.sessions import SessionId, EventKind
from parlant.core.tools import ToolExecutionError
from tests.test_utilities import run_service_server


class SessionBuffers(EventEmitterFactory):
    def __init__(self, agent_store: AgentStore) -> None:
        self.agent_store = agent_store
        self.for_session: dict[SessionId, EventBuffer] = {}

    async def create_event_emitter(
        self,
        emitting_agent_id: AgentId,
        session_id: SessionId,
    ) -> EventEmitter:
        agent = await self.agent_store.read_agent(emitting_agent_id)
        buffer = EventBuffer(emitting_agent=agent)
        self.for_session[session_id] = buffer
        return buffer


@fixture
async def agent(container: Container) -> Agent:
    return await container[AgentStore].create_agent(
        name="Test Agent",
        max_steps=2,
    )


@fixture
async def tool_context(agent: Agent) -> ToolContext:
    return ToolContext(
        agent_id=agent.id,
        session_id="test_session",
        customer_id="test_customer",
    )


def create_client(
    server: PluginServer,
    event_emitter_factory: EventEmitterFactory,
) -> PluginClient:
    tracer = LocalTracer()
    logger = StdoutLogger(tracer)
    return PluginClient(
        url=server.url,
        event_emitter_factory=event_emitter_factory,
        logger=logger,
        tracer=tracer,
    )


@tool
def _contextless_tool() -> ToolResult:
    return ToolResult({})


class RepackagedStream(httpx.AsyncByteStream):
    def __init__(self, body: bytes, piece_size: int) -> None:
        self._body = body
        self._piece_size = piece_size

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self._body), self._piece_size):
            yield self._body[start : start + self._piece_size]


class RepackagingTransport(httpx.AsyncHTTPTransport):
    """Delivers the server's real response in pieces of a chosen size, as a network might.

    A large `piece_size` delivers the whole body in one read. `drop_last` cuts that
    many bytes off the end of a tool call's response."""

    def __init__(self, piece_size: int, drop_last: int = 0) -> None:
        super().__init__()
        self._piece_size = piece_size
        self._drop_last = drop_last

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await super().handle_async_request(request)
        body = await response.aread()
        await response.aclose()

        if self._drop_last and request.url.path.endswith("/calls"):
            body = body[: -self._drop_last]

        return httpx.Response(
            status_code=response.status_code,
            headers={"content-type": response.headers["content-type"]},
            stream=RepackagedStream(body, self._piece_size),
        )


async def test_that_optional_tool_parameters_are_marked_as_optional() -> None:
    @tool
    def my_tool(
        context: ToolContext,
        arg_1: int,
        arg_2: Optional[int] = None,
        arg_3: int | None = None,
    ) -> ToolResult:
        return ToolResult({})

    assert len(my_tool.tool.required) == 1
    assert "arg_1" in my_tool.tool.required


async def test_that_a_plugin_with_no_configured_tools_returns_no_tools(
    container: Container,
) -> None:
    async with run_service_server([]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()
            assert not tools


async def test_that_a_decorated_tool_can_be_called_directly(tool_context: ToolContext) -> None:
    @tool
    def my_tool(context: ToolContext, arg_1: int, arg_2: Optional[int]) -> ToolResult:
        """My tool's description"""
        return ToolResult(arg_1 * (arg_2 or 0))

    assert my_tool(tool_context, 2, None).data == 0
    assert my_tool(tool_context, 2, 1).data == 2
    assert my_tool(tool_context, 2, 2).data == 4
    assert my_tool(tool_context, arg_1=2, arg_2=3).data == 6


async def test_that_a_plugin_with_one_configured_tool_returns_that_tool(
    container: Container,
) -> None:
    @tool
    def my_tool(context: ToolContext, arg_1: int, arg_2: Optional[int]) -> ToolResult:
        """My tool's description"""
        return ToolResult(arg_1 * (arg_2 or 0))

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            listed_tools = await client.list_tools()
            assert len(listed_tools) == 1
            assert my_tool.tool == listed_tools[0]


def test_that_pick_narration_picks_a_message_or_none() -> None:
    assert pick_narration("Looking that up…") == "Looking that up…"
    assert pick_narration(["only one"]) == "only one"
    options = ["a", "b", "c"]
    assert pick_narration(options) in options
    assert pick_narration(None) is None
    assert pick_narration("") is None
    assert pick_narration([]) is None


# Container-free tests of the narration mechanics (the round-trip tests below exercise the
# same thing end-to-end over HTTP, but require the DI container fixture).


def test_that_static_narration_is_on_the_tool_and_a_callable_is_kept_off() -> None:
    @tool(narration="Looking that up…")
    def static_tool(context: ToolContext) -> ToolResult:
        """desc"""
        return ToolResult({})

    assert static_tool.tool.narration == "Looking that up…"  # visible without resolution
    assert static_tool.narration == "Looking that up…"  # also stashed on the entry

    def narrate(context: ToolContext) -> str:
        return "dynamic"

    @tool(narration=narrate)
    def dynamic_tool(context: ToolContext) -> ToolResult:
        """desc"""
        return ToolResult({})

    assert dynamic_tool.tool.narration is None  # callable never on the serializable dataclass
    assert dynamic_tool.narration is narrate  # only on the entry


async def test_that_recompute_resolves_a_callable_narration_with_the_tool_context() -> None:
    @tool(narration=lambda context: f"Helping {context.customer_id}…")
    def my_tool(context: ToolContext) -> ToolResult:
        """desc"""
        return ToolResult({})

    ctx = ToolContext(agent_id="a", session_id="s", customer_id="bob")
    resolved = await _recompute_and_marshal_tool(my_tool.tool, {}, ctx, my_tool.narration)
    assert resolved.narration == "Helping bob…"


async def test_that_recompute_passes_static_narration_through() -> None:
    @tool(narration=["one", "two"])
    def my_tool(context: ToolContext) -> ToolResult:
        """desc"""
        return ToolResult({})

    ctx = ToolContext(agent_id="a", session_id="s", customer_id="c")
    resolved = await _recompute_and_marshal_tool(my_tool.tool, {}, ctx, my_tool.narration)
    assert list(resolved.narration or []) == ["one", "two"]


def test_that_the_plugin_client_reconstructs_narration_from_json() -> None:
    tracer = LocalTracer()
    client = PluginClient(
        url="http://localhost",
        event_emitter_factory=cast(Any, None),
        logger=StdoutLogger(tracer),
        tracer=tracer,
    )
    base: dict[str, Any] = {
        "name": "t",
        "creation_utc": datetime.now().isoformat(),
        "description": "",
        "metadata": {},
        "parameters": {},
        "required": [],
        "consequential": False,
        "overlap": ToolOverlap.AUTO.value,
    }
    assert client._tool_from_json({**base, "narration": "hi"}).narration == "hi"
    assert client._tool_from_json({**base, "narration": ["a", "b"]}).narration == ["a", "b"]
    assert client._tool_from_json(base).narration is None  # older server omits the field


async def test_that_a_plugin_round_trips_static_narration(
    container: Container, tool_context: ToolContext
) -> None:
    @tool(narration="Looking that up…")
    def my_tool(context: ToolContext) -> ToolResult:
        """My tool's description"""
        return ToolResult({})

    # The static form is visible on the dataclass without resolution (in-process use).
    assert my_tool.tool.narration == "Looking that up…"

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            assert (await client.read_tool(my_tool.tool.name)).narration == "Looking that up…"
            resolved = await client.resolve_tool(my_tool.tool.name, tool_context)
            assert resolved.narration == "Looking that up…"


async def test_that_a_plugin_round_trips_sequence_narration(
    container: Container, tool_context: ToolContext
) -> None:
    options = ["Checking the catalog…", "One moment…"]

    @tool(narration=options)
    def my_tool(context: ToolContext) -> ToolResult:
        """My tool's description"""
        return ToolResult({})

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            resolved = await client.resolve_tool(my_tool.tool.name, tool_context)
            assert list(resolved.narration or []) == options


async def test_that_a_callable_narration_is_resolved_server_side_with_the_tool_context(
    container: Container, tool_context: ToolContext
) -> None:
    @tool(narration=lambda context: f"Helping {context.customer_id}…")
    def my_tool(context: ToolContext) -> ToolResult:
        """My tool's description"""
        return ToolResult({})

    # The callable lives only on the ToolEntry, never on the (serializable) dataclass.
    assert my_tool.tool.narration is None

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            # read_tool doesn't resolve callables, so narration is absent there...
            assert (await client.read_tool(my_tool.tool.name)).narration is None
            # ...but resolve_tool runs the callable server-side with the ToolContext.
            resolved = await client.resolve_tool(my_tool.tool.name, tool_context)
            assert resolved.narration == f"Helping {tool_context.customer_id}…"


async def test_that_a_plugin_reads_a_tool(container: Container) -> None:
    @tool(metadata={"test-metadata": {"one": 1}})
    def my_tool(context: ToolContext, arg_1: int, arg_2: Optional[int]) -> ToolResult:
        """My tool's description"""
        return ToolResult(arg_1 * (arg_2 or 0))

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            returned_tool = await client.read_tool(my_tool.tool.name)
            assert my_tool.tool.name == returned_tool.name
            assert my_tool.tool.description == returned_tool.description
            assert my_tool.tool.metadata == returned_tool.metadata
            assert my_tool.tool.required == returned_tool.required

            for param_name, (param_descriptor, param_options) in my_tool.tool.parameters.items():
                (returned_param_descriptor, returned_param_options) = returned_tool.parameters[
                    param_name
                ]
                assert param_descriptor == returned_param_descriptor

                for option_name, option_field in ToolParameterOptions.model_fields.items():
                    if not option_field.exclude:
                        assert (
                            param_options.model_dump()[option_name]
                            == returned_param_options.model_dump()[option_name]
                        )


async def test_that_a_plugin_calls_a_tool(tool_context: ToolContext, container: Container) -> None:
    @tool
    def my_tool(context: ToolContext, arg_1: int, arg_2: int) -> ToolResult:
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": 4},
            )
            assert result.data == 8


async def test_that_a_plugin_raises_an_informative_exception_if_tool_call_failed_on_server_side(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(context: ToolContext, arg_1: int, arg_2: int) -> ToolResult:
        raise Exception("Bananas are tasty")

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            try:
                await client.call_tool(
                    my_tool.tool.name,
                    tool_context,
                    arguments={"arg_1": 2, "arg_2": 4},
                )
            except Exception as exc:
                assert "Bananas are tasty" in str(exc)
                return
            assert False, "Expected exception was not raised"


async def test_that_a_plugin_calls_an_async_tool(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    async def my_tool(context: ToolContext, arg_1: int, arg_2: int) -> ToolResult:
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": 4},
            )
            assert result.data == 8


async def test_that_a_plugin_tool_has_access_to_the_current_session_agent_and_customer(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    async def my_tool(context: ToolContext) -> ToolResult:
        return ToolResult(
            {
                "session_id": context.session_id,
                "agent_id": context.agent_id,
                "customer_id": context.customer_id,
            }
        )

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={},
            )

            data = cast(Mapping[str, str], result.data)

            assert data["session_id"] == tool_context.session_id
            assert data["agent_id"] == tool_context.agent_id
            assert data["customer_id"] == tool_context.customer_id


async def test_that_a_plugin_tool_can_emit_events(
    tool_context: ToolContext,
    container: Container,
    agent: Agent,
) -> None:
    @tool
    async def my_tool(context: ToolContext) -> ToolResult:
        await context.emit_status("typing", {"tool": "my_tool"})
        await context.emit_message("Hello, cherry-pie!")
        await context.emit_message("How are you?")
        await context.emit_custom({"Custom": "Event"})
        return ToolResult({"number": 123})

    buffers = SessionBuffers(container[AgentStore])

    async with run_service_server([my_tool]) as server:
        async with create_client(
            server,
            event_emitter_factory=buffers,
        ) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={},
            )

            emitted_events = buffers.for_session[SessionId(tool_context.session_id)].events

            assert len(emitted_events) == 4

            assert emitted_events[0].kind == EventKind.STATUS
            assert emitted_events[0].data == {"status": "typing", "data": {"tool": "my_tool"}}

            assert emitted_events[1].kind == EventKind.MESSAGE
            assert emitted_events[1].data == {
                "message": "Hello, cherry-pie!",
                "participant": {"id": agent.id, "display_name": agent.name},
            }

            assert emitted_events[2].kind == EventKind.MESSAGE
            assert emitted_events[2].data == {
                "message": "How are you?",
                "participant": {"id": agent.id, "display_name": agent.name},
            }

            assert emitted_events[3].kind == EventKind.CUSTOM
            assert emitted_events[3].data == {"Custom": "Event"}

            assert result.data == {"number": 123}


async def test_that_a_plugin_tool_can_emit_events_and_ultimately_fail_with_an_error(
    tool_context: ToolContext,
    container: Container,
    agent: Agent,
) -> None:
    @tool
    async def my_tool(context: ToolContext) -> ToolResult:
        await context.emit_message("Hello, cherry-pie!")
        await context.emit_message("How are you?")
        await asyncio.sleep(1)
        raise Exception("Tool failed")

    buffers = SessionBuffers(container[AgentStore])

    async with run_service_server([my_tool]) as server:
        async with create_client(
            server,
            event_emitter_factory=buffers,
        ) as client:
            with pytest.raises(ToolExecutionError):
                await client.call_tool(
                    my_tool.tool.name,
                    tool_context,
                    arguments={},
                )

            emitted_events = buffers.for_session[SessionId(tool_context.session_id)].events

            assert len(emitted_events) == 2

            assert emitted_events[0].kind == EventKind.MESSAGE
            assert emitted_events[0].data == {
                "message": "Hello, cherry-pie!",
                "participant": {"id": agent.id, "display_name": agent.name},
            }

            assert emitted_events[1].kind == EventKind.MESSAGE
            assert emitted_events[1].data == {
                "message": "How are you?",
                "participant": {"id": agent.id, "display_name": agent.name},
            }


async def test_that_a_plugin_tool_with_enum_parameter_can_be_called(
    tool_context: ToolContext,
    container: Container,
) -> None:
    class ProductCategory(enum.Enum):
        CATEGORY_A = "category_a"
        CATEGORY_B = "category_b"

    @tool
    async def my_enum_tool(context: ToolContext, category: ProductCategory) -> ToolResult:
        return ToolResult(category.value)

    async with run_service_server([my_enum_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()

            assert tools
            result = await client.call_tool(
                my_enum_tool.tool.name,
                tool_context,
                arguments={"category": "category_a"},
            )

            assert result.data == "category_a"


async def test_that_a_plugin_tool_with_optional_enum_parameter_can_be_called(
    tool_context: ToolContext,
    container: Container,
) -> None:
    class ProductCategory(enum.Enum):
        CATEGORY_A = "category_a"
        CATEGORY_B = "category_b"

    @tool
    async def my_enum_tool(context: ToolContext, category: Optional[ProductCategory]) -> ToolResult:
        return ToolResult({})

    async with run_service_server([my_enum_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()

            assert tools
            result = await client.call_tool(
                my_enum_tool.tool.name,
                tool_context,
                arguments={"category": None},
            )

            assert result.data == {}


async def test_that_a_plugin_tool_with_enum_list_parameter_can_be_called(
    tool_context: ToolContext,
    container: Container,
) -> None:
    class ProductCategory(enum.Enum):
        CATEGORY_A = "category_a"
        CATEGORY_B = "category_b"

    @tool
    async def my_enum_tool(context: ToolContext, categories: list[ProductCategory]) -> ToolResult:
        return ToolResult(",".join(c.value for c in categories))

    async with run_service_server([my_enum_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()

            assert tools
            result = await client.call_tool(
                my_enum_tool.tool.name,
                tool_context,
                arguments={"categories": ["category_a", "category_b"]},
            )

            assert result.data == "category_a,category_b"


async def test_that_a_plugin_tool_with_datetime_parameter_can_be_called(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    async def my_tool(context: ToolContext, date: datetime) -> ToolResult:
        return ToolResult(date.day)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()

            assert tools
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"date": "2025-01-01"},
            )

            assert result.data == 1


async def test_that_a_plugin_tool_with_base_model_parameter_can_be_called(
    tool_context: ToolContext,
    container: Container,
) -> None:
    class Person(BaseModel):
        name: str
        age: int

    @tool
    async def my_tool(context: ToolContext, person: Person) -> ToolResult:
        return ToolResult(f"{person.name} {person.age}")

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()

            assert tools
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"person": json.dumps({"name": "Dor", "age": 32})},
            )

            assert result.data == "Dor 32"


async def test_that_a_plugin_calls_a_tool_with_an_optional_param(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(context: ToolContext, arg_1: int, arg_2: Optional[int] = None) -> ToolResult:
        assert arg_2
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": 4},
            )
            assert result.data == 8


async def test_that_a_plugin_calls_a_tool_with_an_optional_param_and_a_None_arg(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(context: ToolContext, arg_1: int, arg_2: Optional[int] = None) -> ToolResult:
        if not arg_2:
            arg_2 = 1
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": None},
            )
            assert result.data == 2


async def test_that_a_plugin_tool_with_an_optional_base_model_parameter_can_be_called(
    tool_context: ToolContext,
    container: Container,
) -> None:
    class Person(BaseModel):
        name: str
        age: int

    @tool
    async def my_tool(context: ToolContext, person: Optional[Person] = None) -> ToolResult:
        assert person
        return ToolResult(f"{person.name} {person.age}")

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()

            assert tools
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"person": json.dumps({"name": "Dor", "age": 32})},
            )

            assert result.data == "Dor 32"


async def test_that_a_plugin_tool_with_an_optional_base_model_parameter_and_a_None_value_can_be_called(
    tool_context: ToolContext,
    container: Container,
) -> None:
    class Person(BaseModel):
        name: str
        age: int

    @tool
    async def my_tool(context: ToolContext, person: Optional[Person] = None) -> ToolResult:
        return ToolResult(person is None)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()

            assert tools
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"person": None},
            )

            assert result.data


async def test_that_a_plugin_calls_a_tool_with_a_union_param(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(context: ToolContext, arg_1: int, arg_2: int | None = None) -> ToolResult:
        assert arg_2
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": 4},
            )
            assert result.data == 8


async def test_that_a_plugin_tool_with_an_annotated_enum_parameter_can_be_called(
    tool_context: ToolContext,
    container: Container,
) -> None:
    class ProductCategory(enum.Enum):
        CATEGORY_A = "category_a"
        CATEGORY_B = "category_b"

    @tool
    async def my_enum_tool(
        context: ToolContext,
        category: Annotated[ProductCategory, ToolParameterOptions()],
    ) -> ToolResult:
        return ToolResult(category.value)

    async with run_service_server([my_enum_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            tools = await client.list_tools()

            assert tools
            result = await client.call_tool(
                my_enum_tool.tool.name,
                tool_context,
                arguments={"category": "category_a"},
            )

            assert result.data == "category_a"


async def test_that_a_plugin_calls_a_tool_with_an_annotated_optional_param(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(
        context: ToolContext,
        arg_1: int,
        arg_2: Annotated[Optional[int], ToolParameterOptions()] = None,
    ) -> ToolResult:
        assert arg_2
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": 4},
            )
            assert result.data == 8


async def test_that_a_plugin_calls_a_tool_with_an_annotated_optional_param_and_a_None_arg(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(
        context: ToolContext,
        arg_1: int,
        arg_2: Annotated[Optional[int], ToolParameterOptions()] = None,
    ) -> ToolResult:
        if not arg_2:
            arg_2 = 1
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": None},
            )
            assert result.data == 2


async def test_that_a_plugin_calls_a_tool_with_an_annotated_union_param(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(
        context: ToolContext,
        arg_1: int,
        arg_2: Annotated[int | None, ToolParameterOptions()] = None,
    ) -> ToolResult:
        assert arg_2
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": 4},
            )
            assert result.data == 8


async def test_that_a_plugin_tool_that_returns_a_huge_payload_raises_an_error(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def huge_payload_tool(context: ToolContext) -> ToolResult:
        huge_payload = {f"key_{i}": "value" for i in range(10000)}
        return ToolResult({"size": len(huge_payload), "payload": huge_payload})

    async with run_service_server([huge_payload_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            with raises(ToolResultError) as exc:
                await client.call_tool(huge_payload_tool.tool.name, tool_context, arguments={})

            assert "Response exceeds 16KB limit" in str(exc.value)


async def test_that_a_plugin_tool_result_larger_than_a_single_network_read_arrives_whole(
    tool_context: ToolContext,
    container: Container,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(plugins, "TOOL_RESULT_MAX_PAYLOAD_KB", 1024)

    report = {f"key_{i}": "value" for i in range(10000)}

    @tool
    def large_report_tool(context: ToolContext) -> ToolResult:
        return ToolResult(report)

    async with run_service_server([large_report_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(large_report_tool.tool.name, tool_context, arguments={})

            assert result.data == report


@pytest.mark.parametrize("piece_size", [1, 7, 1024 * 1024])
async def test_that_plugin_tool_events_and_result_arrive_whole_however_the_response_is_split(
    tool_context: ToolContext,
    container: Container,
    piece_size: int,
) -> None:
    @tool
    async def my_tool(context: ToolContext) -> ToolResult:
        await context.emit_status("typing", {"tool": "my_tool"})
        await context.emit_message('Braces } { and "quotes"')
        await context.emit_custom({"Custom": "Event"})
        return ToolResult({"greeting": "שלום 👋"})

    buffers = SessionBuffers(container[AgentStore])

    async with run_service_server([my_tool]) as server:
        async with create_client(server, event_emitter_factory=buffers) as client:
            client._http_client = httpx.AsyncClient(transport=RepackagingTransport(piece_size))

            async with client._http_client:
                result = await client.call_tool(my_tool.tool.name, tool_context, arguments={})

            events = buffers.for_session[SessionId(tool_context.session_id)].events

            assert [e.kind for e in events] == [
                EventKind.STATUS,
                EventKind.MESSAGE,
                EventKind.CUSTOM,
            ]
            assert cast(Mapping[str, Any], events[1].data)["message"] == 'Braces } { and "quotes"'
            assert result.data == {"greeting": "שלום 👋"}


async def test_that_the_payload_limit_applies_to_a_whole_result_that_arrives_in_small_pieces(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def huge_payload_tool(context: ToolContext) -> ToolResult:
        return ToolResult("x" * 20 * 1024)

    async with run_service_server([huge_payload_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            client._http_client = httpx.AsyncClient(transport=RepackagingTransport(4096))

            async with client._http_client:
                with raises(ToolResultError) as exc:
                    await client.call_tool(huge_payload_tool.tool.name, tool_context, arguments={})

            assert "Response exceeds 16KB limit" in str(exc.value)


async def test_that_the_payload_limit_does_not_add_up_separate_chunks_that_arrive_together(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    async def my_tool(context: ToolContext) -> ToolResult:
        await context.emit_message("x" * 10 * 1024)
        return ToolResult("y" * 10 * 1024)

    buffers = SessionBuffers(container[AgentStore])

    async with run_service_server([my_tool]) as server:
        async with create_client(server, event_emitter_factory=buffers) as client:
            client._http_client = httpx.AsyncClient(transport=RepackagingTransport(1024 * 1024))

            async with client._http_client:
                result = await client.call_tool(my_tool.tool.name, tool_context, arguments={})

            assert result.data == "y" * 10 * 1024


async def test_that_a_plugin_tool_response_that_is_cut_off_raises_an_error_that_says_why(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(context: ToolContext) -> ToolResult:
        return ToolResult("Bananas are tasty")

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            client._http_client = httpx.AsyncClient(transport=RepackagingTransport(4096, 5))

            async with client._http_client:
                with raises(ToolResultError) as exc:
                    await client.call_tool(my_tool.tool.name, tool_context, arguments={})

            assert "not complete, valid JSON" in str(exc.value)


async def test_that_a_plugin_server_may_separate_its_chunks_with_newlines(
    tool_context: ToolContext,
    container: Container,
) -> None:
    app = FastAPI()

    @app.get("/tools/my_tool")
    async def read_tool() -> dict[str, Any]:
        return {"tool": jsonable_encoder(_contextless_tool.tool)}

    @app.post("/tools/my_tool/calls")
    async def call_tool() -> PlainTextResponse:
        result = json.dumps({"result": jsonable_encoder(ToolResult("Done"))})
        return PlainTextResponse(f'{{"message": "Working on it"}}\n{result}\n')

    server = PluginServer(tools=[])
    buffers = SessionBuffers(container[AgentStore])

    async with create_client(server, event_emitter_factory=buffers) as client:
        client._http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app))

        async with client._http_client:
            result = await client.call_tool("my_tool", tool_context, arguments={})

    assert len(buffers.for_session[SessionId(tool_context.session_id)].events) == 1
    assert result.data == "Done"


async def test_that_calling_a_tool_on_an_unreachable_server_raises_an_error_that_says_why(
    tool_context: ToolContext,
    container: Container,
) -> None:
    async with run_service_server([]) as server:
        pass

    async with create_client(server, container[EventBufferFactory]) as client:
        with raises(ToolExecutionError) as exc:
            await client.call_tool("my_tool", tool_context, arguments={})

        assert "ConnectError" in str(exc.value)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"paramA": 123, "paramX": 999},
    ],
)
async def test_that_a_plugin_raises_tool_error_for_argument_mismatch(
    tool_context: ToolContext,
    container: Container,
    arguments: dict[str, Any],
) -> None:
    @tool
    def mismatch_tool(context: ToolContext, paramA: int) -> ToolResult:
        return ToolResult(paramA)

    async with run_service_server([mismatch_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    mismatch_tool.tool.name,
                    tool_context,
                    arguments=arguments,
                )

            error_msg = str(exc_info.value)
            assert "Expected parameters" in error_msg


@pytest.mark.parametrize(
    "arguments",
    [
        {"paramA": "True"},
        {"paramA": "true"},
        {"paramA": "not_an_int"},
    ],
)
async def test_that_a_plugin_raises_tool_error_for_type_mismatch(
    tool_context: ToolContext,
    container: Container,
    arguments: dict[str, Any],
) -> None:
    @tool
    def typed_tool(context: ToolContext, paramA: int) -> ToolResult:
        return ToolResult(paramA)

    async with run_service_server([typed_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    typed_tool.tool.name,
                    tool_context,
                    arguments=arguments,
                )

            error_msg = str(exc_info.value)
            assert "paramA" in error_msg
            assert (
                "Expected" in error_msg
                or "must be" in error_msg
                or "Failed to convert" in error_msg
            )


@pytest.mark.asyncio
async def test_that_a_plugin_tool_can_return_canned_responses(
    tool_context: ToolContext,
    container: Container,
) -> None:
    canned_responses = [
        "This is a test canned response with {field_name}",
        "Another canned response for testing",
    ]

    @tool
    async def canned_response_tool(context: ToolContext) -> ToolResult:
        return ToolResult({"message": "Executed successfully"}, canned_responses=canned_responses)

    async with run_service_server([canned_response_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                canned_response_tool.tool.name, tool_context, arguments={}
            )

            assert result.canned_responses
            assert len(result.canned_responses) == 2

            assert canned_responses[0] in result.canned_responses
            assert canned_responses[1] in result.canned_responses


async def test_that_tool_decorator_has_default_overlap_auto() -> None:
    @tool
    def my_tool(context: ToolContext) -> ToolResult:
        return ToolResult({})

    assert my_tool.tool.overlap == ToolOverlap.AUTO


async def test_that_tool_decorator_can_set_overlap() -> None:
    @tool(overlap=ToolOverlap.NONE)
    def my_tool(context: ToolContext) -> ToolResult:
        return ToolResult({})

    assert my_tool.tool.overlap == ToolOverlap.NONE


# ─────────────────── find_relevant_tools (offline, no HTTP) ──────────────────


class _KeywordEmbedder(NullEmbedder):
    """A deterministic embedder: a 2-d vector flagging 'weather'/'payment'."""

    async def embed(self, texts: list[str], hints: Mapping[str, Any] = {}) -> EmbeddingResult:
        return EmbeddingResult(
            vectors=[[float("weather" in t.lower()), float("payment" in t.lower())] for t in texts]
        )


@tool
def _weather_tool(context: ToolContext, city: str) -> ToolResult:
    """Look up the current weather for a city."""
    return ToolResult(data={})


@tool
def _payment_tool(context: ToolContext, amount: float) -> ToolResult:
    """Charge a payment to the customer."""
    return ToolResult(data={})


async def test_that_plugin_server_ranks_tools_by_query_relevance() -> None:
    server = PluginServer(
        tools=[_weather_tool, _payment_tool],
        embedder=_KeywordEmbedder(),
    )

    results = await server.find_relevant_tools(
        "what's the weather like?", ["_weather_tool", "_payment_tool"], max_count=2
    )

    assert [r.tool.name for r in results] == ["_weather_tool", "_payment_tool"]
    assert results[0].score > results[1].score


async def test_that_plugin_server_without_an_embedder_preserves_order_and_skips_unknown() -> None:
    server = PluginServer(tools=[_weather_tool, _payment_tool])

    results = await server.find_relevant_tools(
        "anything", ["_payment_tool", "does_not_exist", "_weather_tool"], max_count=5
    )

    # No embedder → listing order (as requested), unknown names silently skipped.
    assert [r.tool.name for r in results] == ["_payment_tool", "_weather_tool"]
    assert all(r.score == 0.0 for r in results)


async def test_that_a_tool_can_be_declared_without_a_context_parameter(
    tool_context: ToolContext,
) -> None:
    @tool
    def my_tool(arg_1: int, arg_2: Optional[int]) -> ToolResult:
        """A tool that needs no context"""
        return ToolResult(arg_1 * (arg_2 or 0))

    assert "context" not in my_tool.tool.parameters
    assert "arg_1" in my_tool.tool.parameters
    assert my_tool(2, 3).data == 6


async def test_that_a_contextless_tool_can_be_called_through_the_plugin_server(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool(arg_1: int, arg_2: int) -> ToolResult:
        """A tool that needs no context"""
        return ToolResult(arg_1 * arg_2)

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={"arg_1": 2, "arg_2": 4},
            )
            assert result.data == 8


async def test_that_a_contextless_tool_with_no_parameters_is_valid(
    tool_context: ToolContext,
    container: Container,
) -> None:
    @tool
    def my_tool() -> ToolResult:
        """A tool with no parameters at all"""
        return ToolResult("pong")

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name,
                tool_context,
                arguments={},
            )
            assert result.data == "pong"


async def test_that_a_plugin_server_fails_fast_with_a_clear_error_when_its_port_is_taken() -> None:
    import socket
    import time

    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    taken_port = blocker.getsockname()[1]

    try:
        start = time.monotonic()

        with raises(RuntimeError) as exc_info:
            async with PluginServer(tools=[], port=taken_port, host="127.0.0.1"):
                pass

        elapsed = time.monotonic() - start

        message = str(exc_info.value)
        assert str(taken_port) in message
        assert "in use" in message.lower() or "bind" in message.lower()
        # Must surface the bind failure promptly, not wait out the startup timeout.
        assert elapsed < 4
    finally:
        blocker.close()


async def test_that_plugin_transport_preserves_decimal_tool_costs(
    tool_context: ToolContext, container: Container
) -> None:
    @tool
    def priced_lookup() -> ToolResult:
        return ToolResult(
            data={"answer": "Ready"}, costs={"Search": Decimal("0.000000000000000000000001")}
        )

    async with run_service_server([priced_lookup]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(priced_lookup.tool.name, tool_context, arguments={})
    assert result.costs == {"Search": Decimal("0.000000000000000000000001")}
