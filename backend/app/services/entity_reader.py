"""Entity reading and filtering via Neo4j Cypher queries."""

import logging
from typing import Any, Optional

from dataclasses import dataclass, field

from ..config import Config

logger = logging.getLogger('mirofish.entity_reader')


@dataclass
class EntityNode:
    """Entity node data — MUST match old ZepEntityReader's EntityNode exactly."""
    uuid: str
    name: str
    labels: list[str]
    summary: str
    attributes: dict[str, Any]
    related_edges: list[dict[str, Any]] = field(default_factory=list)
    related_nodes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "name": self.name,
            "labels": self.labels,
            "summary": self.summary,
            "attributes": self.attributes,
            "related_edges": self.related_edges,
            "related_nodes": self.related_nodes,
        }

    def get_entity_type(self) -> Optional[str]:
        for label in self.labels:
            if label not in ("Entity", "Node", "Episodic"):
                return label
        return None


@dataclass
class FilteredEntities:
    """Filtered entity collection — MUST match old ZepEntityReader's exactly."""
    entities: list[EntityNode]
    entity_types: set[str]
    total_count: int
    filtered_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "entities": [e.to_dict() for e in self.entities],
            "entity_types": list(self.entity_types),
            "total_count": self.total_count,
            "filtered_count": self.filtered_count,
        }


class EntityReader:
    """Read and filter entities from Neo4j graph via Cypher.

    Replaces ZepEntityReader. Uses Neo4j driver from KGClient.
    """

    def __init__(self, kg_client=None):
        if kg_client is None:
            from .kg_client import get_kg_client
            kg_client = get_kg_client()
        self.driver = kg_client.driver

    def get_all_nodes(self, graph_id: str) -> list[dict[str, Any]]:
        """Get all nodes for a graph (group_id)."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n) WHERE n.group_id = $gid "
                "RETURN n.uuid_ AS uuid, n.name AS name, "
                "labels(n) AS labels, n.summary AS summary",
                gid=graph_id,
            )
            nodes = []
            for record in result:
                nodes.append({
                    "uuid": record["uuid"] or "",
                    "name": record["name"] or "",
                    "labels": record["labels"] or [],
                    "summary": record["summary"] or "",
                    "attributes": {},
                })
            logger.info(f"Fetched {len(nodes)} nodes for graph {graph_id}")
            return nodes

    def get_all_edges(self, graph_id: str) -> list[dict[str, Any]]:
        """Get all edges for a graph (group_id)."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (a)-[r]->(b) WHERE r.group_id = $gid "
                "RETURN r.uuid_ AS uuid, r.name AS name, r.fact AS fact, "
                "a.uuid_ AS source_node_uuid, b.uuid_ AS target_node_uuid",
                gid=graph_id,
            )
            edges = []
            for record in result:
                edges.append({
                    "uuid": record["uuid"] or "",
                    "name": record["name"] or "",
                    "fact": record["fact"] or "",
                    "source_node_uuid": record["source_node_uuid"],
                    "target_node_uuid": record["target_node_uuid"],
                    "attributes": {},
                })
            logger.info(f"Fetched {len(edges)} edges for graph {graph_id}")
            return edges

    def get_node_edges(self, node_uuid: str) -> list[dict[str, Any]]:
        """Get edges connected to a specific node."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n)-[r]-(m) WHERE n.uuid_ = $uuid "
                "RETURN r.uuid_ AS uuid, r.name AS name, r.fact AS fact, "
                "startNode(r).uuid_ AS source_node_uuid, "
                "endNode(r).uuid_ AS target_node_uuid",
                uuid=node_uuid,
            )
            edges = []
            for record in result:
                edges.append({
                    "uuid": record["uuid"] or "",
                    "name": record["name"] or "",
                    "fact": record["fact"] or "",
                    "source_node_uuid": record["source_node_uuid"],
                    "target_node_uuid": record["target_node_uuid"],
                    "attributes": {},
                })
            return edges

    def filter_defined_entities(
        self,
        graph_id: str,
        defined_entity_types: Optional[list[str]] = None,
        enrich_with_edges: bool = True,
    ) -> FilteredEntities:
        """Filter nodes to those matching defined entity types.

        Logic: nodes whose labels include something beyond "Entity"/"Node"/"Episodic"
        are considered typed entities.
        """
        all_nodes = self.get_all_nodes(graph_id)
        total_count = len(all_nodes)

        all_edges = self.get_all_edges(graph_id) if enrich_with_edges else []
        node_map = {n["uuid"]: n for n in all_nodes}

        filtered = []
        types_found = set()

        for node in all_nodes:
            labels = node.get("labels", [])
            custom_labels = [l for l in labels if l not in ("Entity", "Node", "Episodic")]
            if not custom_labels:
                continue

            if defined_entity_types:
                matching = [l for l in custom_labels if l in defined_entity_types]
                if not matching:
                    continue
                entity_type = matching[0]
            else:
                entity_type = custom_labels[0]

            types_found.add(entity_type)

            entity = EntityNode(
                uuid=node["uuid"],
                name=node["name"],
                labels=labels,
                summary=node["summary"],
                attributes=node["attributes"],
            )

            if enrich_with_edges:
                related_edges = []
                related_node_uuids = set()
                for edge in all_edges:
                    if edge["source_node_uuid"] == node["uuid"]:
                        related_edges.append({
                            "direction": "outgoing",
                            "edge_name": edge["name"],
                            "fact": edge["fact"],
                            "target_node_uuid": edge["target_node_uuid"],
                        })
                        related_node_uuids.add(edge["target_node_uuid"])
                    elif edge["target_node_uuid"] == node["uuid"]:
                        related_edges.append({
                            "direction": "incoming",
                            "edge_name": edge["name"],
                            "fact": edge["fact"],
                            "source_node_uuid": edge["source_node_uuid"],
                        })
                        related_node_uuids.add(edge["source_node_uuid"])

                entity.related_edges = related_edges
                entity.related_nodes = [
                    {
                        "uuid": uid,
                        "name": node_map[uid]["name"],
                        "labels": node_map[uid]["labels"],
                        "summary": node_map[uid].get("summary", ""),
                    }
                    for uid in related_node_uuids
                    if uid in node_map
                ]

            filtered.append(entity)

        return FilteredEntities(
            entities=filtered,
            entity_types=types_found,
            total_count=total_count,
            filtered_count=len(filtered),
        )

    def get_entity_with_context(
        self,
        graph_id: str,
        entity_uuid: str,
    ) -> Optional[EntityNode]:
        """Get a single entity with its related edges and nodes."""
        with self.driver.session() as session:
            node_result = session.run(
                "MATCH (n) WHERE n.uuid_ = $uuid "
                "RETURN n.uuid_ AS uuid, n.name AS name, "
                "labels(n) AS labels, n.summary AS summary",
                uuid=entity_uuid,
            )
            record = node_result.single()
            if not record:
                return None

            entity = EntityNode(
                uuid=record["uuid"] or "",
                name=record["name"] or "",
                labels=record["labels"] or [],
                summary=record["summary"] or "",
                attributes={},
            )

        edges = self.get_node_edges(entity_uuid)
        all_nodes = self.get_all_nodes(graph_id)
        node_map = {n["uuid"]: n for n in all_nodes}

        related_edges = []
        related_uuids = set()
        for edge in edges:
            if edge["source_node_uuid"] == entity_uuid:
                related_edges.append({
                    "direction": "outgoing",
                    "edge_name": edge["name"],
                    "fact": edge["fact"],
                    "target_node_uuid": edge["target_node_uuid"],
                })
                related_uuids.add(edge["target_node_uuid"])
            else:
                related_edges.append({
                    "direction": "incoming",
                    "edge_name": edge["name"],
                    "fact": edge["fact"],
                    "source_node_uuid": edge["source_node_uuid"],
                })
                related_uuids.add(edge["source_node_uuid"])

        entity.related_edges = related_edges
        entity.related_nodes = [
            {
                "uuid": uid,
                "name": node_map[uid]["name"],
                "labels": node_map[uid]["labels"],
                "summary": node_map[uid].get("summary", ""),
            }
            for uid in related_uuids
            if uid in node_map
        ]

        return entity

    def get_entities_by_type(
        self,
        graph_id: str,
        entity_type: str,
        enrich_with_edges: bool = True,
    ) -> list[EntityNode]:
        """Get all entities of a specific type."""
        result = self.filter_defined_entities(
            graph_id=graph_id,
            defined_entity_types=[entity_type],
            enrich_with_edges=enrich_with_edges,
        )
        return result.entities
