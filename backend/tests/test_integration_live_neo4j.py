"""Live integration test — requires running Neo4j instance.

This test verifies that KGClient can connect to Neo4j, that Graphiti-backed
services can query and mutate the graph, and that the data flow across
graph_builder → entity_reader → graph_tools works end-to-end.

Skip via: pytest -m "not live"
Run only this: pytest tests/test_integration_live_neo4j.py -v -m live
"""

import asyncio
import os
import uuid
from datetime import datetime, timezone

import pytest
from neo4j import GraphDatabase


pytestmark = pytest.mark.live


# Check Neo4j is reachable before running any test in this module
def _neo4j_is_up() -> bool:
    try:
        driver = GraphDatabase.driver(
            os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            auth=(
                os.environ.get("NEO4J_USER", "neo4j"),
                os.environ.get("NEO4J_PASSWORD", "changeme"),
            ),
        )
        with driver.session() as session:
            session.run("RETURN 1").single()
        driver.close()
        return True
    except Exception:
        return False


if not _neo4j_is_up():
    pytest.skip(
        "Neo4j not reachable at NEO4J_URI. Run: docker compose up neo4j -d",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def test_group_id() -> str:
    """Unique group_id for this test run so we don't pollute existing data."""
    return f"test-mirofish-{uuid.uuid4().hex[:8]}"


@pytest.fixture(scope="module")
def kg_client():
    """Real KGClient connected to live Neo4j.

    Uses a single persistent event loop for both initialize and close so
    Graphiti's internal async Neo4j driver can close sockets in the same
    loop they were opened in.
    """
    from app.services.kg_client import KGClient

    loop = asyncio.new_event_loop()
    client = KGClient()
    loop.run_until_complete(client.initialize())
    yield client
    try:
        loop.run_until_complete(client.close())
    finally:
        loop.close()


@pytest.fixture(scope="module", autouse=True)
def cleanup_test_data(kg_client, test_group_id):
    """Wipe test data from Neo4j before AND after this test module runs."""
    with kg_client.driver.session() as session:
        session.run(
            "MATCH (n) WHERE n.group_id = $gid DETACH DELETE n",
            gid=test_group_id,
        )
    yield
    with kg_client.driver.session() as session:
        session.run(
            "MATCH (n) WHERE n.group_id = $gid DETACH DELETE n",
            gid=test_group_id,
        )


class TestKGClientConnection:
    def test_neo4j_driver_responsive(self, kg_client):
        """KGClient's Neo4j driver can execute Cypher."""
        with kg_client.driver.session() as session:
            result = session.run("RETURN 1 AS n").single()
            assert result["n"] == 1

    def test_graphiti_instance_exists(self, kg_client):
        """KGClient exposes a graphiti attribute."""
        assert kg_client.graphiti is not None


class TestEntityReaderLive:
    """Entity reader queries a live Neo4j graph."""

    def test_empty_graph_returns_no_nodes(self, kg_client, test_group_id):
        from app.services.entity_reader import EntityReader

        reader = EntityReader(kg_client=kg_client)
        nodes = reader.get_all_nodes(test_group_id)
        assert nodes == []

    def test_seeded_node_is_returned(self, kg_client, test_group_id):
        """Manually insert a node via Cypher, verify EntityReader reads it."""
        from app.services.entity_reader import EntityReader

        with kg_client.driver.session() as session:
            session.run(
                "CREATE (n:Entity:Person {"
                "uuid_: $uuid, name: $name, group_id: $gid, "
                "summary: $summary, created_at: datetime()})",
                uuid="test-person-1",
                name="Alice Test",
                gid=test_group_id,
                summary="A test person",
            )

        reader = EntityReader(kg_client=kg_client)
        nodes = reader.get_all_nodes(test_group_id)
        assert len(nodes) == 1
        assert nodes[0]["name"] == "Alice Test"
        assert "Person" in nodes[0]["labels"]

    def test_filter_defined_entities(self, kg_client, test_group_id):
        """filter_defined_entities returns nodes matching entity types."""
        from app.services.entity_reader import EntityReader

        with kg_client.driver.session() as session:
            session.run(
                "CREATE (n:Entity:Organization {"
                "uuid_: $uuid, name: $name, group_id: $gid, "
                "summary: '', created_at: datetime()})",
                uuid="test-org-1",
                name="Acme Corp",
                gid=test_group_id,
            )

        reader = EntityReader(kg_client=kg_client)
        filtered = reader.filter_defined_entities(
            test_group_id,
            defined_entity_types=["Person", "Organization"],
            enrich_with_edges=False,
        )
        assert filtered.filtered_count == 2  # Alice + Acme
        assert "Person" in filtered.entity_types
        assert "Organization" in filtered.entity_types


class TestGraphBuilderLive:
    """Graph builder operations against live Neo4j."""

    def test_create_graph_returns_group_id(self, kg_client):
        from app.services.graph_builder import GraphBuilderService

        builder = GraphBuilderService(kg_client=kg_client)
        gid = builder.create_graph("test-graph")
        assert gid.startswith("mirofish_")
        assert len(gid) > len("mirofish_")

    def test_get_graph_info_for_seeded_data(self, kg_client, test_group_id):
        from app.services.graph_builder import GraphBuilderService

        builder = GraphBuilderService(kg_client=kg_client)
        info = builder._get_graph_info(test_group_id)
        # We seeded 2 nodes (Alice + Acme) in the earlier test class
        assert info.node_count >= 2
        assert info.graph_id == test_group_id

    def test_get_graph_data_returns_nodes_and_edges(self, kg_client, test_group_id):
        from app.services.graph_builder import GraphBuilderService

        builder = GraphBuilderService(kg_client=kg_client)
        data = builder.get_graph_data(test_group_id)
        assert data["graph_id"] == test_group_id
        assert data["node_count"] >= 2
        assert isinstance(data["nodes"], list)
        assert isinstance(data["edges"], list)

    def test_delete_graph_removes_all_nodes(self, kg_client):
        """Create a throwaway graph, delete it, verify it's gone."""
        from app.services.graph_builder import GraphBuilderService

        throwaway_gid = f"test-throwaway-{uuid.uuid4().hex[:8]}"

        with kg_client.driver.session() as session:
            session.run(
                "CREATE (n:Entity:Person {"
                "uuid_: 'throwaway-1', name: 'ThrowAway', "
                "group_id: $gid, summary: '', created_at: datetime()})",
                gid=throwaway_gid,
            )

        builder = GraphBuilderService(kg_client=kg_client)
        # Verify seeded
        assert builder._get_graph_info(throwaway_gid).node_count == 1

        # Delete
        builder.delete_graph(throwaway_gid)

        # Verify gone
        assert builder._get_graph_info(throwaway_gid).node_count == 0


class TestGraphToolsLive:
    """Graph tools service against live Neo4j."""

    def test_get_graph_statistics(self, kg_client, test_group_id):
        from app.services.graph_tools import GraphToolsService

        tools = GraphToolsService(kg_client=kg_client)
        stats = tools.get_graph_statistics(test_group_id)
        assert stats["graph_id"] == test_group_id
        assert stats["node_count"] >= 2
        # Entity types from seeded data
        assert "Person" in stats["entity_types"] or "Organization" in stats["entity_types"]

    def test_get_all_nodes_returns_node_info(self, kg_client, test_group_id):
        from app.services.graph_tools import GraphToolsService, NodeInfo

        tools = GraphToolsService(kg_client=kg_client)
        nodes = tools.get_all_nodes(test_group_id)
        assert len(nodes) >= 2
        assert all(isinstance(n, NodeInfo) for n in nodes)
        names = [n.name for n in nodes]
        assert "Alice Test" in names or "Acme Corp" in names

    def test_cypher_fallback_search(self, kg_client, test_group_id):
        """Cypher keyword search finds our seeded data."""
        from app.services.graph_tools import GraphToolsService

        # Seed a relationship with a searchable fact
        with kg_client.driver.session() as session:
            session.run(
                "MATCH (a {uuid_: 'test-person-1'}), (b {uuid_: 'test-org-1'}) "
                "CREATE (a)-[r:WORKS_FOR {"
                "uuid_: 'test-edge-1', name: 'WORKS_FOR', "
                "fact: 'Alice Test works for Acme Corp', "
                "group_id: $gid, created_at: datetime()}]->(b)",
                gid=test_group_id,
            )

        tools = GraphToolsService(kg_client=kg_client)
        result = tools._cypher_search(test_group_id, "Alice", limit=10)
        assert result.total_count >= 1
        assert any("Alice" in f for f in result.facts)


class TestOntologyIngestion:
    """Verify ontology_registry integration with Graphiti-compatible types."""

    def test_build_ontology_produces_valid_types(self):
        from app.services.ontology_registry import build_ontology

        ontology_json = {
            "entity_types": [
                {
                    "name": "Student",
                    "description": "A student",
                    "attributes": [{"name": "major", "description": "Field"}],
                }
            ],
            "edge_types": [
                {
                    "name": "ENROLLED_IN",
                    "description": "Enrollment",
                    "source_targets": [{"source": "Student", "target": "University"}],
                }
            ],
        }
        entity_types, edge_types, edge_map = build_ontology(ontology_json)
        assert "Student" in entity_types
        assert "ENROLLED_IN" in edge_types
        assert ("Student", "University") in edge_map
