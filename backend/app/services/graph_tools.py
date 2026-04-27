"""Graph retrieval tools for Report Agent — Graphiti + Neo4j backend."""

import asyncio
import time
import json
import logging
from typing import Any, Optional
from dataclasses import dataclass, field

from ..config import Config
from ..utils.logger import get_logger
from ..utils.llm_client import LLMClient
from ..utils.locale import t

logger = get_logger('mirofish.graph_tools')


@dataclass
class SearchResult:
    """Search result."""
    facts: list[str]
    edges: list[dict[str, Any]]
    nodes: list[dict[str, Any]]
    query: str
    total_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "facts": self.facts,
            "edges": self.edges,
            "nodes": self.nodes,
            "query": self.query,
            "total_count": self.total_count,
        }

    def to_text(self) -> str:
        text_parts = [f"Search query: {self.query}", f"Found {self.total_count} results"]
        if self.facts:
            text_parts.append("\n### Related facts:")
            for i, fact in enumerate(self.facts, 1):
                text_parts.append(f"{i}. {fact}")
        return "\n".join(text_parts)


@dataclass
class NodeInfo:
    """Node info."""
    uuid: str
    name: str
    labels: list[str]
    summary: str
    attributes: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "name": self.name,
            "labels": self.labels,
            "summary": self.summary,
            "attributes": self.attributes,
        }

    def to_text(self) -> str:
        entity_type = next((l for l in self.labels if l not in ("Entity", "Node", "Episodic")), "Unknown")
        return f"Entity: {self.name} (Type: {entity_type})\nSummary: {self.summary}"


@dataclass
class EdgeInfo:
    """Edge info with temporal data."""
    uuid: str
    name: str
    fact: str
    source_node_uuid: str
    target_node_uuid: str
    source_node_name: str = ""
    target_node_name: str = ""
    created_at: Optional[str] = None
    valid_at: Optional[str] = None
    invalid_at: Optional[str] = None
    expired_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "name": self.name,
            "fact": self.fact,
            "source_node_uuid": self.source_node_uuid,
            "target_node_uuid": self.target_node_uuid,
            "source_node_name": self.source_node_name,
            "target_node_name": self.target_node_name,
            "created_at": self.created_at,
            "valid_at": self.valid_at,
            "invalid_at": self.invalid_at,
            "expired_at": self.expired_at,
        }

    def to_text(self) -> str:
        status = "Active" if not self.invalid_at else "Expired"
        return f"[{status}] {self.source_node_name} --{self.name}--> {self.target_node_name}: {self.fact}"


@dataclass
class InsightForgeResult:
    """Deep insight retrieval result."""
    main_query: str
    sub_queries: list[str]
    facts: list[str]
    entity_insights: list[dict[str, Any]]
    relationship_chains: list[str]
    total_results: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "main_query": self.main_query,
            "sub_queries": self.sub_queries,
            "facts": self.facts,
            "entity_insights": self.entity_insights,
            "relationship_chains": self.relationship_chains,
            "total_results": self.total_results,
        }

    def to_text(self) -> str:
        parts = [f"InsightForge Analysis: {self.main_query}"]
        parts.append(f"Sub-queries explored: {len(self.sub_queries)}")
        if self.facts:
            parts.append("\n### Key Facts:")
            for i, f in enumerate(self.facts, 1):
                parts.append(f"{i}. {f}")
        if self.entity_insights:
            parts.append("\n### Entity Insights:")
            for ei in self.entity_insights:
                parts.append(f"- {ei.get('name', 'Unknown')}: {ei.get('summary', '')}")
        if self.relationship_chains:
            parts.append("\n### Relationship Chains:")
            for rc in self.relationship_chains:
                parts.append(f"- {rc}")
        return "\n".join(parts)


@dataclass
class PanoramaResult:
    """Broad panorama search result."""
    query: str
    active_facts: list[str]
    historical_facts: list[str]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    total_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "active_facts": self.active_facts,
            "historical_facts": self.historical_facts,
            "nodes": self.nodes,
            "edges": self.edges,
            "total_count": self.total_count,
        }

    def to_text(self) -> str:
        parts = [f"Panorama Search: {self.query}"]
        parts.append(f"Total items: {self.total_count}")
        if self.active_facts:
            parts.append(f"\n### Active Facts ({len(self.active_facts)}):")
            for f in self.active_facts:
                parts.append(f"- {f}")
        if self.historical_facts:
            parts.append(f"\n### Historical Facts ({len(self.historical_facts)}):")
            for f in self.historical_facts:
                parts.append(f"- {f}")
        return "\n".join(parts)


# Keep for backward compat with report_agent.py
@dataclass
class AgentInterview:
    agent_name: str
    agent_type: str
    responses: list[str]

@dataclass
class InterviewResult:
    topic: str
    agents_interviewed: int
    interviews: list[AgentInterview]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "agents_interviewed": self.agents_interviewed,
            "interviews": [{"agent_name": a.agent_name, "agent_type": a.agent_type, "responses": a.responses} for a in self.interviews],
            "summary": self.summary,
        }

    def to_text(self) -> str:
        parts = [f"Interview Topic: {self.topic}", f"Agents interviewed: {self.agents_interviewed}"]
        for a in self.interviews:
            parts.append(f"\n### {a.agent_name} ({a.agent_type}):")
            for r in a.responses:
                parts.append(f"  - {r}")
        if self.summary:
            parts.append(f"\n### Summary: {self.summary}")
        return "\n".join(parts)


class GraphToolsService:
    """Graph retrieval tools backed by Graphiti search and Neo4j Cypher.

    Replaces ZepToolsService.
    """

    MAX_RETRIES = 3
    RETRY_DELAY = 2.0

    def __init__(self, kg_client=None, llm_client: Optional[LLMClient] = None):
        if kg_client is None:
            from .kg_client import get_kg_client
            kg_client = get_kg_client()
        self.kg_client = kg_client
        self.driver = kg_client.driver
        self._llm_client = llm_client
        logger.info("GraphToolsService initialized")

    @property
    def llm(self) -> LLMClient:
        if self._llm_client is None:
            self._llm_client = LLMClient()
        return self._llm_client

    def search_graph(
        self,
        graph_id: str,
        query: str,
        limit: int = 10,
        scope: str = "edges",
    ) -> SearchResult:
        """Semantic search via Graphiti.

        Creates a fresh Graphiti instance per call so the async Neo4j driver
        sockets live entirely within one event loop (safe from background
        threads and repeated calls).
        """
        async def _search() -> list:
            graphiti = self.kg_client.make_graphiti()
            try:
                return await graphiti.search(query=query, group_ids=[graph_id])
            finally:
                await graphiti.close()

        try:
            results = asyncio.run(_search())

            facts = []
            edges = []
            nodes = []
            for r in results[:limit]:
                if hasattr(r, 'fact') and r.fact:
                    facts.append(r.fact)
                if hasattr(r, 'source_node_uuid'):
                    edges.append({
                        "uuid": getattr(r, 'uuid', ''),
                        "name": getattr(r, 'name', ''),
                        "fact": getattr(r, 'fact', ''),
                        "source_node_uuid": r.source_node_uuid,
                        "target_node_uuid": getattr(r, 'target_node_uuid', ''),
                    })
                if hasattr(r, 'name') and not hasattr(r, 'source_node_uuid'):
                    nodes.append({
                        "uuid": getattr(r, 'uuid', ''),
                        "name": r.name,
                        "summary": getattr(r, 'summary', ''),
                    })

            return SearchResult(
                facts=facts,
                edges=edges,
                nodes=nodes,
                query=query,
                total_count=len(facts),
            )
        except Exception as e:
            logger.warning(f"Graphiti search failed, falling back to Cypher: {e}")
            return self._cypher_search(graph_id, query, limit)

    def _cypher_search(self, graph_id: str, query: str, limit: int = 10) -> SearchResult:
        """Fallback keyword search via Neo4j Cypher."""
        facts = []
        edges = []
        with self.driver.session() as session:
            result = session.run(
                "MATCH (a)-[r]->(b) WHERE r.group_id = $gid "
                "AND (toLower(r.fact) CONTAINS toLower($q) "
                "OR toLower(r.name) CONTAINS toLower($q) "
                "OR toLower(a.name) CONTAINS toLower($q) "
                "OR toLower(b.name) CONTAINS toLower($q)) "
                "RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact, "
                "a.uuid AS src_uuid, b.uuid AS tgt_uuid, "
                "a.name AS src_name, b.name AS tgt_name "
                "LIMIT $limit",
                gid=graph_id, q=query, limit=limit,
            )
            for record in result:
                if record["fact"]:
                    facts.append(record["fact"])
                edges.append({
                    "uuid": record["uuid"] or "",
                    "name": record["name"] or "",
                    "fact": record["fact"] or "",
                    "source_node_uuid": record["src_uuid"],
                    "target_node_uuid": record["tgt_uuid"],
                })

        return SearchResult(facts=facts, edges=edges, nodes=[], query=query, total_count=len(facts))

    def get_all_nodes(self, graph_id: str) -> list[NodeInfo]:
        """Get all nodes for a graph."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n) WHERE n.group_id = $gid "
                "RETURN n.uuid AS uuid, n.name AS name, "
                "labels(n) AS labels, n.summary AS summary",
                gid=graph_id,
            )
            return [
                NodeInfo(
                    uuid=r["uuid"] or "",
                    name=r["name"] or "",
                    labels=r["labels"] or [],
                    summary=r["summary"] or "",
                    attributes={},
                )
                for r in result
            ]

    def get_all_edges(self, graph_id: str, include_temporal: bool = True) -> list[EdgeInfo]:
        """Get all edges for a graph."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (a)-[r]->(b) WHERE r.group_id = $gid "
                "RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact, "
                "a.uuid AS src_uuid, b.uuid AS tgt_uuid, "
                "a.name AS src_name, b.name AS tgt_name, "
                "r.created_at AS created_at, r.valid_at AS valid_at, "
                "r.invalid_at AS invalid_at, r.expired_at AS expired_at",
                gid=graph_id,
            )
            return [
                EdgeInfo(
                    uuid=r["uuid"] or "",
                    name=r["name"] or "",
                    fact=r["fact"] or "",
                    source_node_uuid=r["src_uuid"],
                    target_node_uuid=r["tgt_uuid"],
                    source_node_name=r["src_name"] or "",
                    target_node_name=r["tgt_name"] or "",
                    created_at=str(r["created_at"]) if r["created_at"] else None,
                    valid_at=str(r["valid_at"]) if r["valid_at"] else None,
                    invalid_at=str(r["invalid_at"]) if r["invalid_at"] else None,
                    expired_at=str(r["expired_at"]) if r["expired_at"] else None,
                )
                for r in result
            ]

    def get_node_detail(self, node_uuid: str) -> Optional[NodeInfo]:
        """Get detail for a single node."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n) WHERE n.uuid = $uuid "
                "RETURN n.uuid AS uuid, n.name AS name, "
                "labels(n) AS labels, n.summary AS summary",
                uuid=node_uuid,
            )
            record = result.single()
            if not record:
                return None
            return NodeInfo(
                uuid=record["uuid"] or "",
                name=record["name"] or "",
                labels=record["labels"] or [],
                summary=record["summary"] or "",
                attributes={},
            )

    def get_node_edges(self, graph_id: str, node_uuid: str) -> list[EdgeInfo]:
        """Get edges for a specific node."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (a)-[r]-(b) WHERE a.uuid = $uuid AND r.group_id = $gid "
                "RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact, "
                "startNode(r).uuid AS src_uuid, endNode(r).uuid AS tgt_uuid, "
                "startNode(r).name AS src_name, endNode(r).name AS tgt_name, "
                "r.created_at AS created_at, r.valid_at AS valid_at, "
                "r.invalid_at AS invalid_at",
                uuid=node_uuid, gid=graph_id,
            )
            return [
                EdgeInfo(
                    uuid=r["uuid"] or "",
                    name=r["name"] or "",
                    fact=r["fact"] or "",
                    source_node_uuid=r["src_uuid"],
                    target_node_uuid=r["tgt_uuid"],
                    source_node_name=r["src_name"] or "",
                    target_node_name=r["tgt_name"] or "",
                    created_at=str(r["created_at"]) if r["created_at"] else None,
                    valid_at=str(r["valid_at"]) if r["valid_at"] else None,
                    invalid_at=str(r["invalid_at"]) if r["invalid_at"] else None,
                )
                for r in result
            ]

    def get_entities_by_type(self, graph_id: str, entity_type: str, limit: int = 100) -> list[NodeInfo]:
        """Get entities of a specific type."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n) WHERE n.group_id = $gid AND $label IN labels(n) "
                "RETURN n.uuid AS uuid, n.name AS name, "
                "labels(n) AS labels, n.summary AS summary "
                "LIMIT $limit",
                gid=graph_id, label=entity_type, limit=limit,
            )
            return [
                NodeInfo(
                    uuid=r["uuid"] or "",
                    name=r["name"] or "",
                    labels=r["labels"] or [],
                    summary=r["summary"] or "",
                    attributes={},
                )
                for r in result
            ]

    def get_entity_summary(
        self,
        graph_id: str,
        entity_uuid: str = "",
        entity_name: str = "",
    ) -> dict[str, Any]:
        """Get entity with relationship summary.

        The report agent passes ``entity_name`` (a human-readable name).
        We look up by name via Cypher if no UUID is provided.
        """
        if not entity_uuid and entity_name:
            # Look up UUID by name
            with self.driver.session() as session:
                result = session.run(
                    "MATCH (n) WHERE n.group_id = $gid AND n.name = $name "
                    "RETURN n.uuid AS uuid LIMIT 1",
                    gid=graph_id, name=entity_name,
                )
                record = result.single()
                if record and record["uuid"]:
                    entity_uuid = record["uuid"]
                else:
                    return {"error": f"Entity not found: {entity_name}"}

        node = self.get_node_detail(entity_uuid)
        if not node:
            return {"error": "Entity not found"}

        edges = self.get_node_edges(graph_id, entity_uuid)
        return {
            "entity": node.to_dict(),
            "relationships": [e.to_dict() for e in edges],
            "relationship_count": len(edges),
        }

    def get_graph_statistics(self, graph_id: str) -> dict[str, Any]:
        """Get graph statistics."""
        with self.driver.session() as session:
            node_result = session.run(
                "MATCH (n) WHERE n.group_id = $gid "
                "RETURN count(n) AS node_count",
                gid=graph_id,
            )
            node_count = node_result.single()["node_count"]

            edge_result = session.run(
                "MATCH ()-[r]->() WHERE r.group_id = $gid "
                "RETURN count(r) AS edge_count",
                gid=graph_id,
            )
            edge_count = edge_result.single()["edge_count"]

            type_result = session.run(
                "MATCH (n) WHERE n.group_id = $gid "
                "UNWIND labels(n) AS label "
                "WITH label WHERE NOT label IN ['Entity', 'Node', 'Episodic'] "
                "RETURN DISTINCT label ORDER BY label",
                gid=graph_id,
            )
            entity_types = [r["label"] for r in type_result]

        return {
            "graph_id": graph_id,
            "node_count": node_count,
            "edge_count": edge_count,
            "entity_types": entity_types,
        }

    def get_simulation_context(self, graph_id: str, simulation_requirement: str = "") -> dict[str, Any]:
        """Get full simulation context for report generation.

        Returns the structure expected by ``report_agent.py``:
        ``graph_statistics`` with ``total_nodes``, ``total_edges``,
        ``entity_types`` (dict), plus ``total_entities`` and ``related_facts``.
        """
        nodes = self.get_all_nodes(graph_id)
        edges = self.get_all_edges(graph_id)
        stats = self.get_graph_statistics(graph_id)

        # Build entity_types as dict {type_name: count} — report_agent expects keys()
        entity_type_counts: dict[str, int] = {}
        for n in nodes:
            for label in n.labels:
                if label not in ("Entity", "Node", "Episodic"):
                    entity_type_counts[label] = entity_type_counts.get(label, 0) + 1

        # Collect facts from edges
        related_facts = [e.fact for e in edges if e.fact]

        # Count typed entities (those with labels beyond Entity/Node/Episodic)
        total_entities = sum(
            1 for n in nodes
            if any(l not in ("Entity", "Node", "Episodic") for l in n.labels)
        )

        return {
            "graph_statistics": {
                "total_nodes": stats["node_count"],
                "total_edges": stats["edge_count"],
                "entity_types": entity_type_counts,
            },
            "total_entities": total_entities,
            "related_facts": related_facts,
            "nodes": [n.to_dict() for n in nodes[:50]],
            "edges": [e.to_dict() for e in edges[:100]],
        }

    def insight_forge(
        self,
        graph_id: str,
        query: str,
        simulation_requirement: str = "",
        report_context: str = "",
    ) -> InsightForgeResult:
        """Deep retrieval with auto-generated sub-questions."""
        # Generate sub-queries via LLM
        sub_queries = self._generate_sub_queries(query, simulation_requirement)

        all_facts = []
        entity_insights = []
        relationship_chains = []
        seen_facts = set()

        # Search with main query + each sub-query
        for q in [query] + sub_queries:
            result = self.search_graph(graph_id, q, limit=10)
            for fact in result.facts:
                if fact not in seen_facts:
                    seen_facts.add(fact)
                    all_facts.append(fact)

        # Get entity insights from nodes
        nodes = self.get_all_nodes(graph_id)
        for node in nodes[:20]:
            if node.summary:
                entity_insights.append({
                    "name": node.name,
                    "type": next((l for l in node.labels if l not in ("Entity", "Node", "Episodic")), "Unknown"),
                    "summary": node.summary,
                })

        # Get relationship chains from edges
        edges = self.get_all_edges(graph_id, include_temporal=True)
        for edge in edges[:30]:
            if edge.fact:
                chain = f"{edge.source_node_name} --[{edge.name}]--> {edge.target_node_name}: {edge.fact}"
                relationship_chains.append(chain)

        return InsightForgeResult(
            main_query=query,
            sub_queries=sub_queries,
            facts=all_facts,
            entity_insights=entity_insights,
            relationship_chains=relationship_chains,
            total_results=len(all_facts) + len(entity_insights) + len(relationship_chains),
        )

    def _generate_sub_queries(self, query: str, simulation_requirement: str = "") -> list[str]:
        """Generate sub-queries via LLM."""
        try:
            context = f"Simulation requirement: {simulation_requirement}\n" if simulation_requirement else ""
            prompt = (
                f"{context}"
                f"For the following query, generate 3 sub-questions that would help provide "
                f"a comprehensive analysis. Return ONLY a JSON array of strings.\n\n"
                f"Query: {query}\n\n"
                f"Return format: [\"sub-question 1\", \"sub-question 2\", \"sub-question 3\"]"
            )
            response = self.llm.chat(prompt)
            # Extract JSON array from response
            import re
            match = re.search(r'\[.*?\]', response, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception as e:
            logger.warning(f"Failed to generate sub-queries: {e}")

        # Fallback: simple keyword extraction
        return [
            f"What are the key entities related to {query}?",
            f"What are the main relationships in {query}?",
            f"What trends or patterns exist in {query}?",
        ]

    def panorama_search(self, graph_id: str, query: str = "", include_expired: bool = True) -> PanoramaResult:
        """Get complete graph panorama including expired facts."""
        nodes = self.get_all_nodes(graph_id)
        edges = self.get_all_edges(graph_id, include_temporal=True)

        active_facts = []
        historical_facts = []
        for edge in edges:
            if edge.fact:
                if edge.invalid_at:
                    historical_facts.append(f"[Expired] {edge.fact}")
                else:
                    active_facts.append(edge.fact)

        return PanoramaResult(
            query=query,
            active_facts=active_facts,
            historical_facts=historical_facts,
            nodes=[n.to_dict() for n in nodes],
            edges=[e.to_dict() for e in edges],
            total_count=len(nodes) + len(edges),
        )

    def quick_search(self, graph_id: str, query: str, limit: int = 20) -> SearchResult:
        """Quick search — alias for search_graph."""
        return self.search_graph(graph_id, query, limit=limit)

    def interview_agents(
        self,
        simulation_id: str = "",
        interview_requirement: str = "",
        simulation_requirement: str = "",
        max_agents: int = 3,
        # Legacy parameter names for backward compatibility
        graph_id: str = "",
        interview_topic: str = "",
        num_agents: int = 0,
    ) -> InterviewResult:
        """Interview simulation agents — reads from action logs, not graph."""
        # Normalize parameter names (report_agent uses interview_requirement/max_agents)
        topic = interview_requirement or interview_topic
        agent_count = max_agents or num_agents or 3
        import os
        sim_dir = os.path.join(Config.OASIS_SIMULATION_DATA_DIR, simulation_id)
        interviews = []

        # Try to read agent profiles
        profiles_path = os.path.join(sim_dir, "reddit_profiles.json")
        if os.path.exists(profiles_path):
            with open(profiles_path, 'r') as f:
                profiles = json.load(f)

            for profile in profiles[:agent_count]:
                name = profile.get("name", profile.get("user_name", "Unknown"))
                agent_type = profile.get("source_entity_type", "Agent")
                persona = profile.get("persona", "")

                # Use LLM to generate interview response based on persona
                try:
                    prompt = (
                        f"You are {name}. Your persona: {persona[:500]}\n\n"
                        f"Topic: {topic}\n"
                        f"Give a brief response (2-3 sentences) from this persona's perspective."
                    )
                    response = self.llm.chat(prompt)
                    interviews.append(AgentInterview(
                        agent_name=name,
                        agent_type=agent_type,
                        responses=[response],
                    ))
                except Exception as e:
                    logger.warning(f"Interview failed for {name}: {e}")

        return InterviewResult(
            topic=topic,
            agents_interviewed=len(interviews),
            interviews=interviews,
            summary=f"Interviewed {len(interviews)} agents about '{topic}'",
        )
