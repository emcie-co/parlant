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

from __future__ import annotations

from datetime import date
import enum
from typing import TYPE_CHECKING, Annotated, Optional

from pytest import raises

from parlant.core.agents import AgentStore
from parlant.core.container import Container
from parlant.core.emission.event_buffer import EventBufferFactory
from parlant.core.services.tools.plugins import _recompute_and_marshal_tool, tool
from parlant.core.tools import ToolContext, ToolParameterOptions, ToolResult
from tests.core.stable.services.tools.test_plugin_client import create_client
from tests.test_utilities import run_service_server

if TYPE_CHECKING:
    from decimal import Decimal


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


async def list_names(ctx: ToolContext, unused: Decimal | None = None) -> list[str]:
    return [ctx.customer_id]


def _context() -> ToolContext:
    return ToolContext(agent_id="a", session_id="s", customer_id="bob")


def test_that_a_tool_with_postponed_annotations_is_described_by_its_actual_types() -> None:
    @tool
    def my_tool(
        context: ToolContext,
        text: str,
        color: Color,
        day: Optional[date] = None,
        tags: Annotated[list[str], ToolParameterOptions(description="The tags")] = [],
        count: int | None = None,
    ) -> ToolResult:
        return ToolResult({})

    parameters = {name: descriptor for name, (descriptor, _) in my_tool.tool.parameters.items()}

    assert list(parameters) == ["text", "color", "day", "tags", "count"]
    assert parameters["text"]["type"] == "string"
    assert parameters["color"]["enum"] == ["red", "blue"]
    assert parameters["day"]["type"] == "date"
    assert parameters["tags"]["type"] == "array"
    assert parameters["tags"]["description"] == "The tags"
    assert parameters["count"]["type"] == "integer"
    assert my_tool.tool.required == ["text", "color"]


async def test_that_a_tool_with_postponed_annotations_is_called_with_its_actual_types(
    container: Container,
) -> None:
    @tool
    def my_tool(context: ToolContext, color: Color, count: int) -> ToolResult:
        return ToolResult([context.customer_id, color is Color.BLUE, count + 1])

    agent = await container[AgentStore].create_agent(name="Test Agent")
    context = ToolContext(agent_id=agent.id, session_id="s", customer_id="bob")

    async with run_service_server([my_tool]) as server:
        async with create_client(server, container[EventBufferFactory]) as client:
            result = await client.call_tool(
                my_tool.tool.name, context, {"color": "blue", "count": "2"}
            )

    assert result.data == ["bob", True, 3]


async def test_that_a_choice_provider_with_postponed_annotations_gets_the_tool_context() -> None:
    @tool
    def my_tool(
        context: ToolContext,
        name: Annotated[str, ToolParameterOptions(choice_provider=list_names)],
    ) -> ToolResult:
        return ToolResult({})

    resolved = await _recompute_and_marshal_tool(my_tool.tool, {}, _context())

    assert resolved.parameters["name"][0]["enum"] == ["bob"]


def test_that_an_annotation_missing_at_runtime_is_named_in_the_error() -> None:
    with raises(AssertionError, match="price: Annotation 'Decimal' can't be resolved"):

        @tool
        def my_tool(context: ToolContext, price: Decimal) -> ToolResult:
            return ToolResult({})
