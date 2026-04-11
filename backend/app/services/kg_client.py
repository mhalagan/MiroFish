"""Graphiti + Neo4j client management for MiroFish.

**Thread-safety note**: Graphiti's underlying async Neo4j driver binds its
connection pool sockets to the event loop they were first used in. Reusing
a single Graphiti instance across multiple ``asyncio.run()`` calls (which
each create and close a fresh event loop) — or across threads — results in
``RuntimeError: Task ... attached to a different loop``.

MiroFish's Flask backend spawns background threads for long operations and
uses ``asyncio.run()`` to bridge sync-to-async. To make this work correctly
we:

1. Share a **sync** Neo4j driver via ``KGClient.driver`` — the sync driver
   is thread-safe and loop-independent, used for all Cypher queries.
2. Create a **fresh** Graphiti instance for each async operation via
   ``KGClient.make_graphiti()`` — callers wrap one full lifecycle
   (create → use → close) inside a single ``asyncio.run()`` so no
   Graphiti state leaks across loops.
"""

import asyncio
import logging
from typing import Optional

from graphiti_core import Graphiti
from neo4j import GraphDatabase

from ..config import Config

logger = logging.getLogger('mirofish.kg_client')


# Module-level flag — Graphiti indices/constraints only need to be built once
# per Neo4j database, and build_indices_and_constraints() is idempotent.
_indices_built = False


class KGClient:
    """Holds a shared Neo4j sync driver and creates fresh Graphiti instances.

    The sync ``driver`` is thread-safe and shared across all callers for
    Cypher queries. Graphiti instances are created per async operation via
    ``make_graphiti()`` to avoid event-loop binding issues.
    """

    def __init__(
        self,
        neo4j_uri: Optional[str] = None,
        neo4j_user: Optional[str] = None,
        neo4j_password: Optional[str] = None,
    ) -> None:
        uri = neo4j_uri or Config.NEO4J_URI
        user = neo4j_user or Config.NEO4J_USER
        password = neo4j_password or Config.NEO4J_PASSWORD
        if not password:
            raise ValueError("NEO4J_PASSWORD 未配置")

        self._uri = uri
        self._user = user
        self._password = password
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    def make_graphiti(self) -> Graphiti:
        """Construct a fresh Graphiti instance.

        Each call returns a new instance. The caller must use it inside a
        single ``asyncio.run()`` block and close it in that same block, e.g.::

            async def ingest():
                graphiti = kg_client.make_graphiti()
                try:
                    await graphiti.add_episode(...)
                finally:
                    await graphiti.close()

            asyncio.run(ingest())
        """
        return Graphiti(self._uri, self._user, self._password)

    def close(self) -> None:
        """Close the shared Neo4j sync driver."""
        self._driver.close()
        logger.info("KGClient Neo4j driver closed")

    @property
    def driver(self):
        """Neo4j sync driver — thread-safe, shared across callers."""
        return self._driver


async def ensure_indices(graphiti: Graphiti) -> None:
    """Build Graphiti indices/constraints once per process.

    Must be called inside the same event loop that will use ``graphiti``.
    Idempotent — safe to call multiple times; only the first call does work.
    """
    global _indices_built
    if not _indices_built:
        await graphiti.build_indices_and_constraints()
        _indices_built = True
        logger.info("Graphiti indices and constraints built")


# Module-level singleton holds only the thread-safe sync Neo4j driver.
_kg_client: Optional[KGClient] = None


def get_kg_client() -> KGClient:
    """Return the shared KGClient. Safe from any thread."""
    global _kg_client
    if _kg_client is None:
        _kg_client = KGClient()
    return _kg_client


def close_kg_client() -> None:
    """Shutdown the shared KGClient."""
    global _kg_client, _indices_built
    if _kg_client is not None:
        _kg_client.close()
        _kg_client = None
        _indices_built = False
