"""Tests for GraphBuilderService (Graphiti / Neo4j implementation)."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from app.services.graph_builder import GraphBuilderService, GraphInfo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLE_ONTOLOGY = {
    "entity_types": [
        {
            "name": "Person",
            "description": "A person",
            "attributes": [
                {"name": "role", "description": "Job title"},
            ],
        },
    ],
    "edge_types": [
        {
            "name": "KNOWS",
            "description": "Social link",
            "source_targets": [{"source": "Person", "target": "Person"}],
        },
    ],
}


def _make_builder(mock_graphiti=None, mock_driver=None):
    """Create a GraphBuilderService with mocked KGClient.

    KGClient.make_graphiti() returns the mock Graphiti so each call to
    _ingest_chunks gets a fresh instance (as the real code does).
    """
    kg_client = MagicMock()
    kg_client.make_graphiti.return_value = mock_graphiti or AsyncMock()
    kg_client.driver = mock_driver or MagicMock()
    # Reset the module-level indices flag so ensure_indices runs
    import app.services.kg_client as kg_module
    kg_module._indices_built = False
    return GraphBuilderService(kg_client=kg_client)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCreateGraph:
    def test_returns_group_id_string(self):
        builder = _make_builder()
        group_id = builder.create_graph("My Graph")
        assert isinstance(group_id, str)
        assert group_id.startswith("mirofish_")

    def test_returns_unique_ids(self):
        builder = _make_builder()
        ids = {builder.create_graph("g") for _ in range(50)}
        assert len(ids) == 50


class TestIngestChunks:
    @pytest.mark.asyncio
    async def test_calls_add_episode_per_chunk(self):
        mock_graphiti = AsyncMock()
        builder = _make_builder(mock_graphiti=mock_graphiti)

        chunks = ["chunk one", "chunk two", "chunk three"]
        result = await builder._ingest_chunks("grp_1", chunks, SAMPLE_ONTOLOGY)

        assert result == 3
        assert mock_graphiti.add_episode.await_count == 3

    @pytest.mark.asyncio
    async def test_add_episode_called_with_correct_params(self):
        mock_graphiti = AsyncMock()
        builder = _make_builder(mock_graphiti=mock_graphiti)

        await builder._ingest_chunks("grp_1", ["hello world"], SAMPLE_ONTOLOGY)

        call_kwargs = mock_graphiti.add_episode.call_args.kwargs
        assert call_kwargs["name"] == "mirofish-chunk-1"
        assert call_kwargs["episode_body"] == "hello world"
        assert call_kwargs["group_id"] == "grp_1"
        assert call_kwargs["source_description"] == "MiroFish document ingestion"
        assert "entity_types" in call_kwargs
        assert "Person" in call_kwargs["entity_types"]

    @pytest.mark.asyncio
    async def test_continues_on_episode_failure(self):
        mock_graphiti = AsyncMock()
        mock_graphiti.add_episode.side_effect = [
            None,
            Exception("boom"),
            None,
        ]
        builder = _make_builder(mock_graphiti=mock_graphiti)

        result = await builder._ingest_chunks("grp_1", ["a", "b", "c"], SAMPLE_ONTOLOGY)

        # Two succeeded, one failed
        assert result == 2
        assert mock_graphiti.add_episode.await_count == 3

    @pytest.mark.asyncio
    async def test_progress_callback_invoked(self):
        mock_graphiti = AsyncMock()
        builder = _make_builder(mock_graphiti=mock_graphiti)

        calls = []
        def cb(msg, progress):
            calls.append((msg, progress))

        await builder._ingest_chunks("grp_1", ["a", "b"], SAMPLE_ONTOLOGY, progress_callback=cb)

        assert len(calls) == 2
        # Final progress should be 1.0
        assert calls[-1][1] == pytest.approx(1.0)


class TestGetGraphInfo:
    def test_queries_neo4j_and_returns_graph_info(self):
        mock_driver = MagicMock()
        mock_session = MagicMock()
        mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)

        # Node query result
        node_record = MagicMock()
        node_record.__getitem__ = lambda self, key: {
            "labels": ["Entity", "Person"],
            "cnt": 5,
        }[key]
        mock_node_result = MagicMock()
        mock_node_result.__iter__ = MagicMock(return_value=iter([node_record]))

        # Edge query result
        edge_single = MagicMock()
        edge_single.__getitem__ = lambda self, key: {"cnt": 3}[key]
        mock_edge_result = MagicMock()
        mock_edge_result.single.return_value = edge_single

        mock_session.run.side_effect = [mock_node_result, mock_edge_result]

        builder = _make_builder(mock_driver=mock_driver)
        info = builder._get_graph_info("grp_test")

        assert isinstance(info, GraphInfo)
        assert info.graph_id == "grp_test"
        assert info.node_count == 5
        assert info.edge_count == 3
        assert "Person" in info.entity_types
        # "Entity" should be filtered out
        assert "Entity" not in info.entity_types

    def test_to_dict(self):
        info = GraphInfo(
            graph_id="g1",
            node_count=10,
            edge_count=4,
            entity_types=["Person", "Organization"],
        )
        d = info.to_dict()
        assert d["graph_id"] == "g1"
        assert d["node_count"] == 10
        assert d["edge_count"] == 4
        assert "Person" in d["entity_types"]


class TestGetGraphData:
    def test_returns_nodes_and_edges(self):
        mock_driver = MagicMock()
        mock_session = MagicMock()
        mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)

        # Node record
        node_rec = MagicMock()
        node_rec.__getitem__ = lambda self, key: {
            "uuid": "n1",
            "name": "Alice",
            "labels": ["Person"],
            "summary": "A researcher",
            "created_at": "2025-01-01T00:00:00",
        }[key]
        mock_nodes_result = MagicMock()
        mock_nodes_result.__iter__ = MagicMock(return_value=iter([node_rec]))

        # Edge record
        edge_rec = MagicMock()
        edge_rec.__getitem__ = lambda self, key: {
            "uuid": "e1",
            "name": "KNOWS",
            "fact": "Alice knows Bob",
            "source_uuid": "n1",
            "target_uuid": "n2",
            "created_at": "2025-01-01T00:00:00",
            "valid_at": None,
            "invalid_at": None,
            "expired_at": None,
        }[key]
        mock_edges_result = MagicMock()
        mock_edges_result.__iter__ = MagicMock(return_value=iter([edge_rec]))

        mock_session.run.side_effect = [mock_nodes_result, mock_edges_result]

        builder = _make_builder(mock_driver=mock_driver)
        data = builder.get_graph_data("grp_test")

        assert data["graph_id"] == "grp_test"
        assert data["node_count"] == 1
        assert data["edge_count"] == 1
        assert data["nodes"][0]["name"] == "Alice"
        assert data["edges"][0]["fact"] == "Alice knows Bob"
        assert data["edges"][0]["source_node_name"] == "Alice"


class TestDeleteGraph:
    def test_runs_detach_delete_cypher(self):
        mock_driver = MagicMock()
        mock_session = MagicMock()
        mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)

        builder = _make_builder(mock_driver=mock_driver)
        builder.delete_graph("grp_rm")

        mock_session.run.assert_called_once()
        query = mock_session.run.call_args[0][0]
        assert "DETACH DELETE" in query
        assert mock_session.run.call_args[1]["gid"] == "grp_rm"
