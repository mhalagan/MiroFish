"""Tests for KGClient."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from app.services.kg_client import KGClient, ensure_indices


class TestKGClient:
    """Test KGClient construction and lifecycle."""

    @patch('app.services.kg_client.GraphDatabase')
    def test_construction_with_explicit_args(self, mock_gdb):
        """KGClient constructs with explicit Neo4j credentials."""
        client = KGClient(
            neo4j_uri="bolt://test:7687",
            neo4j_user="testuser",
            neo4j_password="testpass",
        )
        mock_gdb.driver.assert_called_once_with(
            "bolt://test:7687", auth=("testuser", "testpass")
        )
        assert client.driver is not None
        assert client._uri == "bolt://test:7687"
        assert client._user == "testuser"
        assert client._password == "testpass"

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
    def test_make_graphiti_creates_fresh_instance(self, mock_gdb, mock_graphiti_cls):
        """make_graphiti() returns a new Graphiti instance each call."""
        client = KGClient(
            neo4j_uri="bolt://test:7687",
            neo4j_user="testuser",
            neo4j_password="testpass",
        )
        g1 = client.make_graphiti()
        g2 = client.make_graphiti()

        # Two separate construction calls
        assert mock_graphiti_cls.call_count == 2
        # Each call used the stored credentials
        mock_graphiti_cls.assert_called_with(
            "bolt://test:7687", "testuser", "testpass"
        )

    @patch('app.services.kg_client.GraphDatabase')
    def test_close_shuts_down_driver(self, mock_gdb):
        """close() shuts down the Neo4j sync driver."""
        mock_driver = MagicMock()
        mock_gdb.driver.return_value = mock_driver

        client = KGClient(neo4j_password="test")
        client.close()

        mock_driver.close.assert_called_once()


class TestEnsureIndices:
    """ensure_indices builds indices once per process."""

    @pytest.mark.asyncio
    async def test_first_call_builds_indices(self):
        """First call to ensure_indices builds the indices."""
        # Reset the module-level flag for this test
        import app.services.kg_client as kg_module
        kg_module._indices_built = False

        mock_graphiti = AsyncMock()
        await ensure_indices(mock_graphiti)
        mock_graphiti.build_indices_and_constraints.assert_called_once()

    @pytest.mark.asyncio
    async def test_subsequent_calls_skip_build(self):
        """After first call, subsequent calls don't rebuild."""
        import app.services.kg_client as kg_module
        kg_module._indices_built = False

        mock_graphiti1 = AsyncMock()
        mock_graphiti2 = AsyncMock()

        await ensure_indices(mock_graphiti1)
        await ensure_indices(mock_graphiti2)

        mock_graphiti1.build_indices_and_constraints.assert_called_once()
        mock_graphiti2.build_indices_and_constraints.assert_not_called()
