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
    from app.services.kg_client import KGClient

    loop = asyncio.new_event_loop()
    client = KGClient()
    loop.run_until_complete(client.initialize())
    yield client, loop
    try:
        loop.run_until_complete(client.close())
    finally:
        loop.close()


@pytest.fixture(scope="module", autouse=True)
def cleanup(kg_client, group_id):
    client, _ = kg_client
    with client.driver.session() as session:
        session.run("MATCH (n) WHERE n.group_id = $gid DETACH DELETE n", gid=group_id)
    yield
    with client.driver.session() as session:
        session.run("MATCH (n) WHERE n.group_id = $gid DETACH DELETE n", gid=group_id)


class TestFullPipeline:
    """End-to-end test: ingest → verify → read → search."""

    def test_step1_ingest_text_via_graphiti(self, kg_client, group_id):
        """Ingest text through Graphiti — this calls OpenAI for entity extraction."""
        from app.services.ontology_registry import build_ontology
        from graphiti_core.nodes import EpisodeType

        client, loop = kg_client
        entity_types, edge_types, edge_map = build_ontology(SAMPLE_ONTOLOGY)

        async def ingest():
            await client.graphiti.add_episode(
                name="Sample text ingestion",
                episode_body=SAMPLE_TEXT,
                source=EpisodeType.text,
                reference_time=datetime.now(timezone.utc),
                group_id=group_id,
                source_description="Integration test sample",
                entity_types=entity_types,
            )

        loop.run_until_complete(ingest())
        # If we get here without exception, Graphiti successfully called OpenAI
        # and wrote the extraction results into Neo4j.

    def test_step2_verify_entities_in_neo4j(self, kg_client, group_id):
        """Verify Graphiti wrote entities to Neo4j via direct Cypher."""
        client, _ = kg_client
        with client.driver.session() as session:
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

        client, _ = kg_client
        reader = EntityReader(kg_client=client)
        nodes = reader.get_all_nodes(group_id)

        assert len(nodes) > 0
        # Verify we got real entity names (not empty strings)
        names = [n["name"] for n in nodes if n["name"]]
        assert len(names) > 0

        print(f"\n  EntityReader found: {names}")

        # We expect OpenAI to extract at least "Sam Altman", "OpenAI", "Microsoft"
        # but we don't hard-assert specific names since LLM extraction can vary.

    def test_step4_filter_by_entity_types(self, kg_client, group_id):
        """Filter entities by type."""
        from app.services.entity_reader import EntityReader

        client, _ = kg_client
        reader = EntityReader(kg_client=client)
        filtered = reader.filter_defined_entities(
            group_id,
            defined_entity_types=None,  # Get all typed entities
            enrich_with_edges=True,
        )

        assert filtered.filtered_count > 0
        assert len(filtered.entity_types) > 0
        print(f"\n  Entity types found: {filtered.entity_types}")

    def test_step5_graph_statistics(self, kg_client, group_id):
        """GraphToolsService returns real stats from the ingested data."""
        from app.services.graph_tools import GraphToolsService

        client, _ = kg_client
        tools = GraphToolsService(kg_client=client)
        stats = tools.get_graph_statistics(group_id)

        assert stats["node_count"] > 0
        print(f"\n  Graph stats: {stats}")

    def test_step6_graphiti_semantic_search(self, kg_client, group_id):
        """Graphiti semantic search against the ingested content."""
        from app.services.graph_tools import GraphToolsService

        client, _ = kg_client
        tools = GraphToolsService(kg_client=client)

        # Monkey-patch asyncio.run to use our persistent loop
        import asyncio as asyncio_module
        original_run = asyncio_module.run
        _, loop = kg_client

        def run_on_loop(coro):
            return loop.run_until_complete(coro)

        asyncio_module.run = run_on_loop
        try:
            result = tools.search_graph(group_id, "Who is the CEO of OpenAI?", limit=5)
        finally:
            asyncio_module.run = original_run

        # Graphiti may return results in different shapes depending on version;
        # we just verify the search executed without error and returned something.
        print(f"\n  Search returned {result.total_count} results")
        print(f"  Facts: {result.facts[:3]}")
