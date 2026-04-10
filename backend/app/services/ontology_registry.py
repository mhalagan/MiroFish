"""Convert MiroFish ontology JSON into Graphiti-compatible Pydantic types."""

import logging
from typing import Any, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger('mirofish.ontology_registry')


def build_entity_types(ontology: dict[str, Any]) -> dict[str, type[BaseModel]]:
    """Convert ontology entity_types JSON into Pydantic BaseModel classes.

    Each entity definition becomes a dynamic Pydantic class with optional
    Field attributes from the ontology's attribute definitions.
    """
    entity_types = {}
    for entity_def in ontology.get("entity_types", []):
        name = entity_def["name"]
        description = entity_def.get("description", f"A {name} entity.")

        # Build class attributes and annotations
        attrs: dict[str, Any] = {"__doc__": description}
        annotations: dict[str, Any] = {}

        for attr_def in entity_def.get("attributes", []):
            attr_name = attr_def["name"]
            attr_desc = attr_def.get("description", attr_name)
            attrs[attr_name] = Field(None, description=attr_desc)
            annotations[attr_name] = Optional[str]

        attrs["__annotations__"] = annotations

        # Create dynamic Pydantic class
        entity_class = type(name, (BaseModel,), attrs)
        entity_types[name] = entity_class

    return entity_types


def build_edge_types(ontology: dict[str, Any]) -> dict[str, type[BaseModel]]:
    """Convert ontology edge_types JSON into Pydantic BaseModel classes."""
    edge_types = {}
    for edge_def in ontology.get("edge_types", []):
        name = edge_def["name"]
        description = edge_def.get("description", f"A {name} relationship.")

        # Convert UPPER_SNAKE_CASE to PascalCase for class name
        class_name = ''.join(word.capitalize() for word in name.split('_'))

        edge_class = type(class_name, (BaseModel,), {"__doc__": description})
        edge_types[name] = edge_class

    return edge_types


def build_edge_type_map(ontology: dict[str, Any]) -> dict[tuple[str, str], list[str]]:
    """Build edge type constraint map from ontology source_targets."""
    edge_map: dict[tuple[str, str], list[str]] = {}
    for edge_def in ontology.get("edge_types", []):
        edge_name = edge_def["name"]
        for st in edge_def.get("source_targets", []):
            source = st.get("source", "Entity")
            target = st.get("target", "Entity")
            key = (source, target)
            if key not in edge_map:
                edge_map[key] = []
            if edge_name not in edge_map[key]:
                edge_map[key].append(edge_name)
    return edge_map


def build_ontology(ontology: dict[str, Any]) -> tuple[
    dict[str, type[BaseModel]],
    dict[str, type[BaseModel]],
    dict[tuple[str, str], list[str]],
]:
    """Convert a full MiroFish ontology JSON into Graphiti-compatible types.

    Returns:
        (entity_types, edge_types, edge_type_map)
    """
    return (
        build_entity_types(ontology),
        build_edge_types(ontology),
        build_edge_type_map(ontology),
    )


def get_default_ontology() -> tuple[
    dict[str, type[BaseModel]],
    dict[str, type[BaseModel]],
    dict[tuple[str, str], list[str]],
]:
    """Return a minimal fallback ontology with Person and Organization types."""

    class Person(BaseModel):
        """A named individual."""
        role: Optional[str] = Field(None, description="Professional role or title")

    class Organization(BaseModel):
        """A company, institution, or organizational entity."""
        org_type: Optional[str] = Field(None, description="Type of organization")

    class RelatesTo(BaseModel):
        """A general relationship between two entities."""

    entity_types = {"Person": Person, "Organization": Organization}
    edge_types = {"RelatesTo": RelatesTo}
    edge_type_map = {
        ("Person", "Organization"): ["RelatesTo"],
        ("Organization", "Person"): ["RelatesTo"],
        ("Person", "Person"): ["RelatesTo"],
        ("Organization", "Organization"): ["RelatesTo"],
    }
    return entity_types, edge_types, edge_type_map
