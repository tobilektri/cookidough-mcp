"""Meal plan / calendar tools."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

from ..context import ToolContext, get_context
from ..models import CalendarDay
from ..session import is_custom_recipe_id, split_recipe_ids

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer


def register(mcp: MCPServer) -> None:
    @mcp.tool()
    async def get_calendar_week(ctx: ToolContext, day: date | None = None) -> list[CalendarDay]:
        """Return the meal plan for the calendar week containing ``day`` (default: today).

        Custom recipes planned in that week are resolved with their name,
        duration, URL and ``is_custom=true``.
        """
        target = day if day is not None else datetime.now(tz=UTC).astimezone().date()
        return await get_context(ctx).session.get_calendar_week(target)

    @mcp.tool()
    async def add_recipes_to_calendar(
        ctx: ToolContext, day: date, recipe_ids: list[str]
    ) -> CalendarDay:
        """Schedule one or more recipes for a specific date in the meal plan.

        Catalogue recipe IDs (e.g. ``"r59322"``) and custom recipe ULIDs
        (e.g. ``"01M5..."``) may be mixed — custom IDs are routed automatically.
        """
        session = get_context(ctx).session
        catalog, custom = split_recipe_ids(recipe_ids)
        result: CalendarDay | None = None
        if catalog:
            result = await session.add_recipes_to_calendar(day, catalog)
        if custom:
            result = await session.add_custom_recipes_to_calendar(day, custom)
        if result is None:
            raise ValueError("Provide at least one recipe ID.")
        return result

    @mcp.tool()
    async def remove_recipe_from_calendar(
        ctx: ToolContext, day: date, recipe_id: str
    ) -> CalendarDay:
        """Remove a single planned recipe (catalogue or custom) from the given date."""
        session = get_context(ctx).session
        if is_custom_recipe_id(recipe_id):
            return await session.remove_custom_recipe_from_calendar(day, recipe_id.strip().upper())
        return await session.remove_recipe_from_calendar(day, recipe_id)

    @mcp.tool()
    async def add_custom_recipes_to_calendar(
        ctx: ToolContext, day: date, recipe_ids: list[str]
    ) -> CalendarDay:
        """Schedule one or more **custom** recipes for the given date.

        Targets the user's own custom recipes (those listed by
        ``list_custom_recipes``). ``add_recipes_to_calendar`` also accepts
        custom ULIDs directly.
        """
        return await get_context(ctx).session.add_custom_recipes_to_calendar(day, recipe_ids)

    @mcp.tool()
    async def remove_custom_recipe_from_calendar(
        ctx: ToolContext, day: date, recipe_id: str
    ) -> CalendarDay:
        """Remove a single planned **custom** recipe from the given date."""
        return await get_context(ctx).session.remove_custom_recipe_from_calendar(day, recipe_id)
