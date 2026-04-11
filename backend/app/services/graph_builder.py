"""
Graph builder service.
Uses Graphiti add_episode() and Neo4j Cypher instead of the Zep Cloud API.
"""

import asyncio
import logging
import uuid
import threading
import traceback
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass

from graphiti_core.nodes import EpisodeType

from ..models.task import TaskManager, TaskStatus
from .text_processor import TextProcessor
from ..utils.locale import t, get_locale, set_locale

logger = logging.getLogger('mirofish.graph_builder')


@dataclass
class GraphInfo:
    """Graph metadata."""
    graph_id: str
    node_count: int
    edge_count: int
    entity_types: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "entity_types": self.entity_types,
        }


class GraphBuilderService:
    """
    Graph builder service.
    Builds knowledge graphs via Graphiti episodes and Neo4j Cypher queries.
    """

    def __init__(self, kg_client: Optional['KGClient'] = None):
        if kg_client is None:
            from .kg_client import get_kg_client
            kg_client = get_kg_client()
        self.kg_client = kg_client
        self.driver = kg_client.driver
        self.task_manager = TaskManager()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_graph(self, name: str) -> str:
        """Generate a group_id for a new graph.

        Graphiti uses group_id namespacing rather than discrete graph objects,
        so no remote API call is needed here.
        """
        group_id = f"mirofish_{uuid.uuid4().hex[:16]}"
        return group_id

    def build_graph_async(
        self,
        text: str,
        ontology: Dict[str, Any],
        graph_name: str = "MiroFish Graph",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        batch_size: int = 3,
    ) -> str:
        """Kick off an asynchronous graph build and return the task id."""
        task_id = self.task_manager.create_task(
            task_type="graph_build",
            metadata={
                "graph_name": graph_name,
                "chunk_size": chunk_size,
                "text_length": len(text),
            },
        )

        current_locale = get_locale()

        thread = threading.Thread(
            target=self._build_graph_worker,
            args=(task_id, text, ontology, graph_name, chunk_size, chunk_overlap, current_locale),
        )
        thread.daemon = True
        thread.start()

        return task_id

    def _get_graph_info(self, group_id: str) -> GraphInfo:
        """Get graph info via Neo4j Cypher."""
        with self.driver.session() as session:
            node_result = session.run(
                "MATCH (n) WHERE n.group_id = $gid "
                "RETURN labels(n) AS labels, count(*) AS cnt",
                gid=group_id,
            )
            node_count = 0
            entity_types: set[str] = set()
            for record in node_result:
                node_count += record["cnt"]
                for label in record["labels"]:
                    if label not in ("Entity", "Node", "Episodic"):
                        entity_types.add(label)

            edge_result = session.run(
                "MATCH ()-[r]->() WHERE r.group_id = $gid RETURN count(r) AS cnt",
                gid=group_id,
            )
            edge_count = edge_result.single()["cnt"]

        return GraphInfo(
            graph_id=group_id,
            node_count=node_count,
            edge_count=edge_count,
            entity_types=list(entity_types),
        )

    def get_graph_data(self, group_id: str) -> Dict[str, Any]:
        """Get full graph data via Neo4j Cypher."""
        with self.driver.session() as session:
            nodes_result = session.run(
                "MATCH (n) WHERE n.group_id = $gid "
                "RETURN n.uuid_ AS uuid, n.name AS name, labels(n) AS labels, "
                "n.summary AS summary, n.created_at AS created_at",
                gid=group_id,
            )
            nodes_data: List[Dict[str, Any]] = []
            node_map: Dict[str, str] = {}
            for record in nodes_result:
                uid = record["uuid"] or ""
                node_map[uid] = record["name"] or ""
                nodes_data.append({
                    "uuid": uid,
                    "name": record["name"] or "",
                    "labels": record["labels"] or [],
                    "summary": record["summary"] or "",
                    "attributes": {},
                    "created_at": str(record["created_at"]) if record["created_at"] else None,
                })

            edges_result = session.run(
                "MATCH (a)-[r]->(b) WHERE r.group_id = $gid "
                "RETURN r.uuid_ AS uuid, r.name AS name, r.fact AS fact, "
                "a.uuid_ AS source_uuid, b.uuid_ AS target_uuid, "
                "r.created_at AS created_at, r.valid_at AS valid_at, "
                "r.invalid_at AS invalid_at, r.expired_at AS expired_at",
                gid=group_id,
            )
            edges_data: List[Dict[str, Any]] = []
            for record in edges_result:
                edges_data.append({
                    "uuid": record["uuid"] or "",
                    "name": record["name"] or "",
                    "fact": record["fact"] or "",
                    "fact_type": record["name"] or "",
                    "source_node_uuid": record["source_uuid"],
                    "target_node_uuid": record["target_uuid"],
                    "source_node_name": node_map.get(record["source_uuid"], ""),
                    "target_node_name": node_map.get(record["target_uuid"], ""),
                    "attributes": {},
                    "created_at": str(record["created_at"]) if record["created_at"] else None,
                    "valid_at": str(record["valid_at"]) if record["valid_at"] else None,
                    "invalid_at": str(record["invalid_at"]) if record["invalid_at"] else None,
                    "expired_at": str(record["expired_at"]) if record["expired_at"] else None,
                    "episodes": [],
                })

        return {
            "graph_id": group_id,
            "nodes": nodes_data,
            "edges": edges_data,
            "node_count": len(nodes_data),
            "edge_count": len(edges_data),
        }

    def delete_graph(self, group_id: str):
        """Delete all graph data for a group_id."""
        with self.driver.session() as session:
            session.run(
                "MATCH (n) WHERE n.group_id = $gid DETACH DELETE n",
                gid=group_id,
            )

    # ------------------------------------------------------------------
    # Async ingestion
    # ------------------------------------------------------------------

    async def _ingest_chunks(
        self,
        group_id: str,
        chunks: List[str],
        ontology: Dict[str, Any],
        progress_callback: Optional[Callable] = None,
    ) -> int:
        """Ingest text chunks as Graphiti episodes.

        Creates a fresh Graphiti instance inside this single async call and
        closes it when done. This ensures Graphiti's internal async Neo4j
        driver sockets live entirely within one event loop, avoiding
        "attached to a different loop" errors when invoked from background
        threads via ``asyncio.run()``.
        """
        from .ontology_registry import build_ontology
        from .kg_client import ensure_indices

        entity_types, _edge_types, _edge_type_map = build_ontology(ontology)

        graphiti = self.kg_client.make_graphiti()
        episodes_created = 0
        total = len(chunks)
        try:
            await ensure_indices(graphiti)

            for i, chunk in enumerate(chunks):
                try:
                    await graphiti.add_episode(
                        name=f"mirofish-chunk-{i + 1}",
                        episode_body=chunk,
                        source=EpisodeType.text,
                        reference_time=datetime.now(timezone.utc),
                        group_id=group_id,
                        source_description="MiroFish document ingestion",
                        entity_types=entity_types,
                    )
                    episodes_created += 1
                except Exception as e:
                    logger.error(f"Failed to ingest chunk {i + 1}: {e}")

                if progress_callback:
                    progress = (i + 1) / total
                    progress_callback(
                        t('progress.sendingBatch', current=i + 1, total=total, chunks=1),
                        progress,
                    )
        finally:
            await graphiti.close()

        return episodes_created

    # ------------------------------------------------------------------
    # Background worker
    # ------------------------------------------------------------------

    def _build_graph_worker(
        self,
        task_id: str,
        text: str,
        ontology: Dict[str, Any],
        graph_name: str,
        chunk_size: int,
        chunk_overlap: int,
        locale: str = 'zh',
    ):
        """Graph build background worker thread."""
        set_locale(locale)
        try:
            self.task_manager.update_task(
                task_id,
                status=TaskStatus.PROCESSING,
                progress=5,
                message=t('progress.startBuildingGraph'),
            )

            # 1. Generate group_id
            group_id = self.create_graph(graph_name)
            self.task_manager.update_task(
                task_id,
                progress=10,
                message=t('progress.graphCreated', graphId=group_id),
            )

            # 2. Chunk text
            chunks = TextProcessor.split_text(text, chunk_size, chunk_overlap)
            total_chunks = len(chunks)
            self.task_manager.update_task(
                task_id,
                progress=20,
                message=t('progress.textSplit', count=total_chunks),
            )

            # 3. Ingest chunks via Graphiti episodes
            def _progress(msg, prog):
                self.task_manager.update_task(
                    task_id,
                    progress=20 + int(prog * 60),  # 20-80%
                    message=msg,
                )

            episodes_created = asyncio.run(
                self._ingest_chunks(group_id, chunks, ontology, _progress)
            )

            # 4. Get graph info
            self.task_manager.update_task(
                task_id,
                progress=90,
                message=t('progress.fetchingGraphInfo'),
            )
            graph_info = self._get_graph_info(group_id)

            # Complete
            self.task_manager.complete_task(task_id, {
                "graph_id": group_id,
                "graph_info": graph_info.to_dict(),
                "chunks_processed": total_chunks,
                "episodes_created": episodes_created,
            })

        except Exception as e:
            error_msg = f"{str(e)}\n{traceback.format_exc()}"
            self.task_manager.fail_task(task_id, error_msg)
