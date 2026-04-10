"""Tests for KGClient."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from app.services.kg_client import KGClient


class TestKGClient:
    """Test KGClient construction and lifecycle."""

    @patch('app.services.kg_client.Graphiti')
    @patch('app.services.kg_client.GraphDatabase')
    def test_construction_with_explicit_args(self, mock_gdb, mock_graphiti):
        """KGClient constructs with explicit Neo4j credentials."""
        client = KGClient(
            neo4j_uri="bolt://test:7687",
            neo4j_user="testuser",
            neo4j_password="testpass",
        )
        mock_gdb.driver.assert_called_once_with(
            "bolt://test:7687", auth=("testuser", "testpass")
        )
        mock_graphiti.assert_called_once_with(
            "bolt://test:7687", "testuser", "testpass"
        )
        assert client.graphiti is not None
        assert client.driver is not None

    def test_construction_fails_without_password(self):
        """KGClient raises ValueError when no password provided."""
        with patch.dict('os.environ', {}, clear=False):
            with patch('app.services.kg_client.Config') as mock_config:
                mock_config.NEO4J_URI = "bolt://localhost:7687"
                mock_config.NEO4J_USER = "neo4j"
                mock_config.NEO4J_PASSWORD = None
                with pytest.raises(ValueError, match="NEO4J_PASSWORD"):
                    KGClient()

    @patch('app.services.kg_client.Graphiti')
    @patch('app.services.kg_client.GraphDatabase')
    @pytest.mark.asyncio
    async def test_initialize_builds_indices(self, mock_gdb, mock_graphiti_cls):
        """initialize() calls build_indices_and_constraints."""
        mock_graphiti = AsyncMock()
        mock_graphiti_cls.return_value = mock_graphiti

        client = KGClient(neo4j_password="test")
        await client.initialize()

        mock_graphiti.build_indices_and_constraints.assert_called_once()

    @patch('app.services.kg_client.Graphiti')
    @patch('app.services.kg_client.GraphDatabase')
    @pytest.mark.asyncio
    async def test_close_shuts_down(self, mock_gdb, mock_graphiti_cls):
        """close() shuts down both Graphiti and Neo4j driver."""
        mock_graphiti = AsyncMock()
        mock_graphiti_cls.return_value = mock_graphiti
        mock_driver = MagicMock()
        mock_gdb.driver.return_value = mock_driver

        client = KGClient(neo4j_password="test")
        await client.close()

        mock_graphiti.close.assert_called_once()
        mock_driver.close.assert_called_once()
