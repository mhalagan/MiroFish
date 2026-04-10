"""Tests for entity_reader."""

import pytest
from unittest.mock import MagicMock, patch

from app.services.entity_reader import EntityReader, EntityNode, FilteredEntities


def _mock_kg_client(nodes_data=None, edges_data=None):
    """Create a mock KGClient with configurable Neo4j query results."""
    client = MagicMock()
    session = MagicMock()
    client.driver.session.return_value.__enter__ = MagicMock(return_value=session)
    client.driver.session.return_value.__exit__ = MagicMock(return_value=False)

    def run_side_effect(query, **kwargs):
        result = MagicMock()
        if "labels(n)" in query and "count" not in query:
            result.__iter__ = MagicMock(return_value=iter(nodes_data or []))
        elif "-[r]->" in query or "-[r]-(" in query:
            result.__iter__ = MagicMock(return_value=iter(edges_data or []))
        elif "n.uuid_" in query:
            record = nodes_data[0] if nodes_data else None
            result.single.return_value = record
        else:
            result.__iter__ = MagicMock(return_value=iter([]))
        return result

    session.run.side_effect = run_side_effect
    return client


class TestEntityReader:
    def test_get_all_nodes(self):
        nodes = [{"uuid": "n1", "name": "Alice", "labels": ["Entity", "Person"], "summary": "A person"}]
        client = _mock_kg_client(nodes_data=nodes)
        reader = EntityReader(kg_client=client)
        result = reader.get_all_nodes("test-graph")
        assert len(result) == 1
        assert result[0]["name"] == "Alice"

    def test_filter_defined_entities_filters_by_type(self):
        nodes = [
            {"uuid": "n1", "name": "Alice", "labels": ["Entity", "Person"], "summary": ""},
            {"uuid": "n2", "name": "Generic", "labels": ["Entity"], "summary": ""},
        ]
        client = _mock_kg_client(nodes_data=nodes, edges_data=[])
        reader = EntityReader(kg_client=client)
        result = reader.filter_defined_entities("test-graph")
        assert result.filtered_count == 1
        assert result.total_count == 2
        assert result.entities[0].name == "Alice"
        assert "Person" in result.entity_types

    def test_entity_node_to_dict(self):
        entity = EntityNode(uuid="1", name="Test", labels=["Entity"], summary="s", attributes={})
        d = entity.to_dict()
        assert d["uuid"] == "1"
        assert d["name"] == "Test"
        assert "related_edges" in d

    def test_get_entity_type(self):
        entity = EntityNode(uuid="1", name="T", labels=["Entity", "Student"], summary="", attributes={})
        assert entity.get_entity_type() == "Student"

    def test_get_entity_type_none(self):
        entity = EntityNode(uuid="1", name="T", labels=["Entity"], summary="", attributes={})
        assert entity.get_entity_type() is None

    def test_filtered_entities_to_dict(self):
        fe = FilteredEntities(entities=[], entity_types={"Person"}, total_count=5, filtered_count=0)
        d = fe.to_dict()
        assert d["total_count"] == 5
        assert "Person" in d["entity_types"]
