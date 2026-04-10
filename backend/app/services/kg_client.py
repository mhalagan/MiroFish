"""Graphiti client setup and lifecycle management for MiroFish."""

import asyncio
import logging
from typing import Optional

from graphiti_core import Graphiti
from neo4j import GraphDatabase

from ..config import Config

logger = logging.getLogger('mirofish.kg_client')


class KGClient:
    """Manages a Graphiti instance connected to Neo4j."""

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

        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self.graphiti = Graphiti(uri, user, password)
        self._initialized = False

    async def initialize(self) -> None:
        """Build Graphiti indices and constraints."""
        if not self._initialized:
            await self.graphiti.build_indices_and_constraints()
            self._initialized = True
            logger.info("KGClient initialized")

    async def close(self) -> None:
        """Clean shutdown."""
        await self.graphiti.close()
        self._driver.close()
        logger.info("KGClient closed")

    @property
    def driver(self):
        """Neo4j driver for direct Cypher queries."""
        return self._driver


# Module-level singleton
_kg_client: Optional[KGClient] = None


def get_kg_client() -> KGClient:
    """Get or create the shared KGClient singleton."""
    global _kg_client
    if _kg_client is None:
        _kg_client = KGClient()
        asyncio.run(_kg_client.initialize())
    return _kg_client


def close_kg_client() -> None:
    """Shutdown the shared KGClient."""
    global _kg_client
    if _kg_client is not None:
        asyncio.run(_kg_client.close())
        _kg_client = None
