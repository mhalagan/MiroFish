"""Tests for ontology_registry."""

import pytest
from pydantic import BaseModel

from app.services.ontology_registry import (
    build_entity_types,
    build_edge_types,
    build_edge_type_map,
    build_ontology,
    get_default_ontology,
)


SAMPLE_ONTOLOGY = {
    "entity_types": [
        {
            "name": "Student",
            "description": "A student entity",
            "attributes": [
                {"name": "full_name", "type": "text", "description": "The student's name"},
                {"name": "major", "type": "text", "description": "Field of study"},
            ],
        },
        {
            "name": "University",
            "description": "An educational institution",
        },
    ],
    "edge_types": [
        {
            "name": "ENROLLED_IN",
            "description": "Student is enrolled in a university",
            "source_targets": [{"source": "Student", "target": "University"}],
        },
        {
            "name": "KNOWS",
            "description": "Social relationship",
            "source_targets": [
                {"source": "Student", "target": "Student"},
            ],
        },
    ],
}


class TestBuildEntityTypes:
    def test_creates_pydantic_classes(self):
        result = build_entity_types(SAMPLE_ONTOLOGY)
        assert "Student" in result
        assert "University" in result
        assert issubclass(result["Student"], BaseModel)
        assert issubclass(result["University"], BaseModel)

    def test_entity_has_attributes(self):
        result = build_entity_types(SAMPLE_ONTOLOGY)
        student = result["Student"]
        fields = student.model_fields
        assert "full_name" in fields
        assert "major" in fields

    def test_entity_has_docstring(self):
        result = build_entity_types(SAMPLE_ONTOLOGY)
        assert result["Student"].__doc__ == "A student entity"

    def test_empty_ontology(self):
        result = build_entity_types({})
        assert result == {}


class TestBuildEdgeTypes:
    def test_creates_pydantic_classes(self):
        result = build_edge_types(SAMPLE_ONTOLOGY)
        assert "ENROLLED_IN" in result
        assert "KNOWS" in result
        assert issubclass(result["ENROLLED_IN"], BaseModel)

    def test_edge_has_docstring(self):
        result = build_edge_types(SAMPLE_ONTOLOGY)
        assert result["ENROLLED_IN"].__doc__ == "Student is enrolled in a university"


class TestBuildEdgeTypeMap:
    def test_maps_source_target_pairs(self):
        result = build_edge_type_map(SAMPLE_ONTOLOGY)
        assert ("Student", "University") in result
        assert "ENROLLED_IN" in result[("Student", "University")]

    def test_multiple_edges_same_pair(self):
        ontology = {
            "edge_types": [
                {"name": "A", "source_targets": [{"source": "X", "target": "Y"}]},
                {"name": "B", "source_targets": [{"source": "X", "target": "Y"}]},
            ]
        }
        result = build_edge_type_map(ontology)
        assert sorted(result[("X", "Y")]) == ["A", "B"]


class TestBuildOntology:
    def test_returns_three_element_tuple(self):
        entity_types, edge_types, edge_type_map = build_ontology(SAMPLE_ONTOLOGY)
        assert len(entity_types) == 2
        assert len(edge_types) == 2
        assert ("Student", "University") in edge_type_map


class TestGetDefaultOntology:
    def test_has_person_and_organization(self):
        entity_types, edge_types, edge_type_map = get_default_ontology()
        assert "Person" in entity_types
        assert "Organization" in entity_types
        assert "RelatesTo" in edge_types
        assert ("Person", "Organization") in edge_type_map
