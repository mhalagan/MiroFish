"""Full pipeline integration test — requires Neo4j AND a real OPENAI_API_KEY.

This exercises the complete Graphiti ingestion pipeline end-to-end:
1. Build an ontology via build_ontology()
2. Ingest text via graphiti.add_episode() (calls OpenAI for entity extraction)
3. Verify entities landed in Neo4j
4. Read them back via EntityReader
5. Search via GraphToolsService
6. Clean up

Skip via: pytest -m "not full_pipeline"
Run only this: pytest tests/test_integration_full_pipeline.py -v

WARNING: Each run of this test calls the OpenAI API (costs a few cents).
"""

import asyncio
import os
import uuid
from datetime import datetime, timezone

import pytest
from neo4j import GraphDatabase


pytestmark = pytest.mark.full_pipeline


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


def _openai_key_is_set() -> bool:
    key = os.environ.get("OPENAI_API_KEY", "")
    return bool(key) and not key.startswith("sk-dummy")


if not _neo4j_is_up():
    pytest.skip(
        "Neo4j not reachable. Run: docker compose up neo4j -d",
        allow_module_level=True,
    )

if not _openai_key_is_set():
    pytest.skip(
        "OPENAI_API_KEY not set to a real value",
        allow_module_level=True,
    )


SAMPLE_TEXT = """
Sam Altman is the CEO of OpenAI, a research company that develops artificial intelligence.
OpenAI created ChatGPT, a conversational AI product.
Microsoft has invested billions of dollars in OpenAI.
Satya Nadella is the CEO of Microsoft.
"""


SAMPLE_ONTOLOGY = {
    "entity_types": [
        {
            "name": "Person",
            "description": "A named individual",
            "attributes": [{"name": "role", "description": "Professional role"}],
        },
        {
            "name": "Organization",
            "description": "A company or institution",
            "attributes": [{"name": "org_type", "description": "Type of organization"}],
        },
        {
            "name": "Product",
            "description": "A software product or service",
        },
    ],
    "edge_types": [
        {
            "name": "CEO_OF",
            "description": "Person is the CEO of an organization",
            "source_targets": [{"source": "Person", "target": "Organization"}],
        },
        {
            "name": "CREATED",
            "description": "Organization created a product",
            "source_targets": [{"source": "Organization", "target": "Product"}],
        },
        {
            "name": "INVESTED_IN",
            "description": "Organization invested in another organization",
            "source_targets": [{"source": "Organization", "target": "Organization"}],
        },
    ],
}


@pytest.fixture(scope="module")
def group_id() -> str:
    return f"full-pipeline-{uuid.uuid4().hex[:8]}"


@pytest.fixture(scope="module")
def kg_client():
    """Plain KGClient — no persistent loop needed anymore.

    With the new architecture, each async operation creates its own fresh
    Graphiti instance inside its own asyncio.run() block, so there's no
    shared event-loop-bound state.
    """
    from app.services.kg_client import KGClient, close_kg_client

    # Reset any module-level singleton state from prior tests
    close_kg_client()

    client = KGClient()
    yield client
    client.close()


@pytest.fixture(scope="module", autouse=True)
def cleanup(kg_client, group_id):
    with kg_client.driver.session() as session:
        session.run("MATCH (n) WHERE n.group_id = $gid DETACH DELETE n", gid=group_id)
    yield
    with kg_client.driver.session() as session:
        session.run("MATCH (n) WHERE n.group_id = $gid DETACH DELETE n", gid=group_id)


class TestFullPipeline:
    """End-to-end test: ingest → verify → read → search."""

    def test_step1_ingest_text_via_graph_builder(self, kg_client, group_id):
        """Ingest text through GraphBuilderService (the real production path).

        This exercises the full chain: make_graphiti() → add_episode() →
        OpenAI extraction → Neo4j write. Uses asyncio.run() the same way
        the Flask API layer does.
        """
        from app.services.graph_builder import GraphBuilderService

        builder = GraphBuilderService(kg_client=kg_client)
        episodes_created = asyncio.run(
            builder._ingest_chunks(group_id, [SAMPLE_TEXT], SAMPLE_ONTOLOGY)
        )
        assert episodes_created == 1

    def test_step2_verify_entities_in_neo4j(self, kg_client, group_id):
        """Verify Graphiti wrote entities to Neo4j via direct Cypher."""
        with kg_client.driver.session() as session:
            result = session.run(
                "MATCH (n) WHERE n.group_id = $gid RETURN count(n) AS cnt",
                gid=group_id,
            ).single()
            node_count = result["cnt"]

        assert node_count > 0, f"Expected entities in Neo4j, got {node_count}"
        print(f"\n  Graphiti extracted {node_count} nodes from sample text")

    def test_step3_read_entities_via_entity_reader(self, kg_client, group_id):
        """EntityReader reads Graphiti-extracted entities."""
        from app.services.entity_reader import EntityReader

        reader = EntityReader(kg_client=kg_client)
        nodes = reader.get_all_nodes(group_id)

        assert len(nodes) > 0
        names = [n["name"] for n in nodes if n["name"]]
        assert len(names) > 0
        print(f"\n  EntityReader found: {names}")

    def test_step4_filter_by_entity_types(self, kg_client, group_id):
        """Filter entities by type."""
        from app.services.entity_reader import EntityReader

        reader = EntityReader(kg_client=kg_client)
        filtered = reader.filter_defined_entities(
            group_id,
            defined_entity_types=None,
            enrich_with_edges=True,
        )

        assert filtered.filtered_count > 0
        assert len(filtered.entity_types) > 0
        print(f"\n  Entity types found: {filtered.entity_types}")

    def test_step5_graph_statistics(self, kg_client, group_id):
        """GraphToolsService returns real stats from the ingested data."""
        from app.services.graph_tools import GraphToolsService

        tools = GraphToolsService(kg_client=kg_client)
        stats = tools.get_graph_statistics(group_id)

        assert stats["node_count"] > 0
        print(f"\n  Graph stats: {stats}")

    def test_step6_graphiti_semantic_search(self, kg_client, group_id):
        """Graphiti semantic search against the ingested content.

        Now that search_graph() creates its own Graphiti instance per call,
        we can just invoke it directly — no loop patching needed.
        """
        from app.services.graph_tools import GraphToolsService

        tools = GraphToolsService(kg_client=kg_client)
        result = tools.search_graph(group_id, "Who is the CEO of OpenAI?", limit=5)

        print(f"\n  Search returned {result.total_count} results")
        print(f"  Facts: {result.facts[:3]}")

    def test_step7_memory_updater_multiple_sends_same_thread(self, kg_client, group_id):
        """GraphMemoryUpdater._send_to_graph must work across multiple calls.

        Previously this would fail because all sends reused one Graphiti
        whose Neo4j sockets were bound to the first asyncio.run()'s loop.
        With per-call Graphiti creation, each send is independent.
        """
        from app.services.graph_memory_updater import GraphMemoryUpdater

        updater = GraphMemoryUpdater(kg_client=kg_client, group_id=group_id)
        # Two consecutive sends — would previously crash on the second one
        updater._send_to_graph("Agent Alice created a post about AI.")
        updater._send_to_graph("Agent Bob liked the post about AI.")
        # If we reached here, both sends succeeded

    def test_step8_background_thread_ingest(self, kg_client, group_id):
        """Critical: the real production path runs _ingest_chunks from a
        background thread via asyncio.run(). This must work without
        'attached to a different loop' errors.
        """
        import threading
        from app.services.graph_builder import GraphBuilderService

        builder = GraphBuilderService(kg_client=kg_client)
        errors = []

        def worker():
            try:
                asyncio.run(
                    builder._ingest_chunks(
                        group_id + "-bg",
                        ["Graphiti is an open-source temporal knowledge graph."],
                        SAMPLE_ONTOLOGY,
                    )
                )
            except Exception as e:
                errors.append(e)

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=60)

        assert not errors, f"Background thread ingestion failed: {errors}"

        # Clean up the bg group_id
        with kg_client.driver.session() as session:
            session.run(
                "MATCH (n) WHERE n.group_id = $gid DETACH DELETE n",
                gid=group_id + "-bg",
            )
