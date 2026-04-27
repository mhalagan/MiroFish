"""Tests for graph_tools."""

import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from app.services.graph_tools import (
    GraphToolsService,
    SearchResult,
    NodeInfo,
    EdgeInfo,
    InsightForgeResult,
    PanoramaResult,
)


def _make_service():
    """Create GraphToolsService with mocked KGClient.

    KGClient.make_graphiti() returns a fresh AsyncMock on each call — this
    matches the new pattern where services create Graphiti per-operation.
    """
    client = MagicMock()
    session = MagicMock()
    client.driver.session.return_value.__enter__ = MagicMock(return_value=session)
    client.driver.session.return_value.__exit__ = MagicMock(return_value=False)
    client.make_graphiti.return_value = AsyncMock()
    return GraphToolsService(kg_client=client), client, session


class TestSearchGraph:
    @patch('app.services.graph_tools.asyncio')
    def test_returns_search_result(self, mock_asyncio):
        service, client, session = _make_service()
        mock_result = MagicMock()
        mock_result.fact = "Test fact"
        mock_result.name = "TestEdge"
        mock_result.source_node_uuid = "src"
        mock_result.target_node_uuid = "tgt"
        mock_result.uuid = "e1"
        mock_asyncio.run.return_value = [mock_result]

        result = service.search_graph("g1", "test query")
        assert isinstance(result, SearchResult)
        assert "Test fact" in result.facts
        assert result.total_count == 1

    def test_cypher_fallback(self):
        service, client, session = _make_service()
        record = {"uuid": "e1", "name": "E", "fact": "A fact", "src_uuid": "s", "tgt_uuid": "t", "src_name": "S", "tgt_name": "T"}
        session.run.return_value = [record]

        result = service._cypher_search("g1", "test")
        assert len(result.facts) == 1
        assert result.facts[0] == "A fact"


class TestGetAllNodes:
    def test_returns_node_list(self):
        service, client, session = _make_service()
        session.run.return_value = [
            {"uuid": "n1", "name": "Alice", "labels": ["Entity", "Person"], "summary": "A person"}
        ]
        nodes = service.get_all_nodes("g1")
        assert len(nodes) == 1
        assert isinstance(nodes[0], NodeInfo)
        assert nodes[0].name == "Alice"


class TestGetAllEdges:
    def test_returns_edge_list_with_temporal(self):
        service, client, session = _make_service()
        session.run.return_value = [{
            "uuid": "e1", "name": "KNOWS", "fact": "Alice knows Bob",
            "src_uuid": "n1", "tgt_uuid": "n2", "src_name": "Alice", "tgt_name": "Bob",
            "created_at": "2026-01-01", "valid_at": "2026-01-01",
            "invalid_at": None, "expired_at": None,
        }]
        edges = service.get_all_edges("g1")
        assert len(edges) == 1
        assert isinstance(edges[0], EdgeInfo)
        assert edges[0].valid_at == "2026-01-01"
        assert edges[0].invalid_at is None


class TestGetGraphStatistics:
    def test_returns_stats(self):
        service, client, session = _make_service()
        call_count = [0]
        def run_side_effect(query, **kwargs):
            result = MagicMock()
            if call_count[0] == 0:
                result.single.return_value = {"node_count": 10}
            elif call_count[0] == 1:
                result.single.return_value = {"edge_count": 15}
            else:
                result.__iter__ = MagicMock(return_value=iter([{"label": "Person"}, {"label": "Org"}]))
            call_count[0] += 1
            return result
        session.run.side_effect = run_side_effect

        stats = service.get_graph_statistics("g1")
        assert stats["node_count"] == 10
        assert stats["edge_count"] == 15
        assert "Person" in stats["entity_types"]


class TestPanoramaSearch:
    def test_separates_active_and_historical(self):
        service, client, session = _make_service()
        session.run.side_effect = [
            # get_all_nodes
            [{"uuid": "n1", "name": "A", "labels": ["Entity"], "summary": ""}],
            # get_all_edges
            [
                {"uuid": "e1", "name": "R1", "fact": "Active fact", "src_uuid": "n1", "tgt_uuid": "n2",
                 "src_name": "A", "tgt_name": "B", "created_at": None, "valid_at": None,
                 "invalid_at": None, "expired_at": None},
                {"uuid": "e2", "name": "R2", "fact": "Old fact", "src_uuid": "n1", "tgt_uuid": "n2",
                 "src_name": "A", "tgt_name": "B", "created_at": None, "valid_at": None,
                 "invalid_at": "2025-01-01", "expired_at": None},
            ],
        ]

        result = service.panorama_search("g1")
        assert isinstance(result, PanoramaResult)
        assert len(result.active_facts) == 1
        assert len(result.historical_facts) == 1
        assert "Active fact" in result.active_facts[0]
        assert "[Expired]" in result.historical_facts[0]


class TestDataclasses:
    def test_search_result_to_text(self):
        r = SearchResult(facts=["fact1"], edges=[], nodes=[], query="q", total_count=1)
        assert "fact1" in r.to_text()

    def test_node_info_to_text(self):
        n = NodeInfo(uuid="1", name="Alice", labels=["Entity", "Person"], summary="A person", attributes={})
        assert "Alice" in n.to_text()
        assert "Person" in n.to_text()

    def test_edge_info_to_text(self):
        e = EdgeInfo(uuid="1", name="KNOWS", fact="knows", source_node_uuid="a", target_node_uuid="b",
                     source_node_name="Alice", target_node_name="Bob")
        assert "Active" in e.to_text()
