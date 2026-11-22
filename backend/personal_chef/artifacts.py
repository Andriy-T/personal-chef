"""Typed recipe artifacts. Schema validation is not nutritional/source verification."""
from typing import Annotated
from urllib.parse import urlsplit

from langchain.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Ingredient(StrictModel):
    name: str = Field(min_length=1, max_length=160)
    quantity: float | None = Field(default=None, ge=0, le=100000, allow_inf_nan=False)
    unit: str = Field(default="", max_length=40)
    estimated: bool = False


class Source(StrictModel):
    title: str = Field(min_length=1, max_length=180)
    url: str = Field(min_length=1, max_length=2048)

    @field_validator("url")
    @classmethod
    def public_url(cls, value):
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Use an absolute HTTP(S) source URL without credentials.")
        return value


class Recipe(StrictModel):
    title: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=600)
    time: str = Field(default="No indicado", max_length=80)
    servings: int | None = Field(default=None, ge=1, le=50)
    servings_estimated: bool = False
    scaled_from_servings: int | None = Field(default=None, ge=1, le=50)
    ingredients: list[Ingredient] = Field(min_length=1, max_length=60)
    steps: list[Annotated[str, Field(min_length=1, max_length=1500)]] = Field(min_length=1, max_length=30)
    notes: str = Field(default="", max_length=2000)
    sources: list[Source] = Field(min_length=1, max_length=1)


@tool
def publish_recipe(recipe: Recipe) -> str:
    """Create/update the printable recipe card AFTER reading its sources with fetch_page.

    Include original source URLs. Never guess missing amounts or servings: use null.
    Mark estimated quantities and servings. Describe substitutions/adaptations in notes.
    Call again to publish the complete updated recipe when the user requests changes.
    This validates the template, not source fidelity or dietary correctness.
    """
    return recipe.model_dump_json()


def extract_artifact(messages, start_index=0):
    """Accept only successful publication tools with sources read in this conversation.

    Full committed tool-call args are used, never partial streaming chunks. A prior
    recipe is not republished when the current turn did not create a new artifact.
    """
    from .tools import is_complete_recipe
    calls, fetched, candidate = {}, set(), None
    for index, message in enumerate(messages):
        for call in getattr(message, "tool_calls", []) or []:
            calls[call["id"]] = call
        if getattr(message, "type", "") != "tool" or getattr(message, "status", "success") != "success":
            continue
        call = calls.get(getattr(message, "tool_call_id", ""), {})
        content = message.content
        if not isinstance(content, str):
            continue
        if call.get("name") == "fetch_page" and is_complete_recipe(content):
            fetched.add(call.get("args", {}).get("url"))
        if call.get("name") == "publish_recipe" and index >= start_index:
            try:
                parsed = Recipe.model_validate_json(content)
                if all(source.url in fetched for source in parsed.sources):
                    candidate = parsed.model_dump(mode="json")
            except ValueError:
                continue
    return candidate
