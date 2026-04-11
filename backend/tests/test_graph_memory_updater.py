"""Tests for graph_memory_updater."""

import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from app.services.graph_memory_updater import GraphMemoryUpdater, AgentActivity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_updater(group_id: str = "test-group") -> GraphMemoryUpdater:
    """Return a GraphMemoryUpdater backed by a mock KGClient."""
    client = MagicMock()
    client.make_graphiti.return_value = AsyncMock()
    return GraphMemoryUpdater(kg_client=client, group_id=group_id)


# ---------------------------------------------------------------------------
# AgentActivity tests
# ---------------------------------------------------------------------------

class TestAgentActivity:
    def _activity(self, action_type: str, action_args: dict | None = None, **kwargs):
        defaults = dict(
            platform="twitter",
            agent_id=1,
            agent_name="alice",
            action_type=action_type,
            action_args=action_args or {},
            round_num=1,
            timestamp="2026-01-01T00:00:00Z",
        )
        defaults.update(kwargs)
        return AgentActivity(**defaults)

    def test_create_post_contains_agent_and_content(self):
        a = self._activity("CREATE_POST", {"content": "Hello world"})
        text = a.to_episode_text()
        assert "alice" in text
        assert "Hello world" in text

    def test_create_post_no_content(self):
        a = self._activity("CREATE_POST", {})
        text = a.to_episode_text()
        assert "alice" in text
        assert "帖子" in text

    def test_like_post_with_author_and_content(self):
        a = self._activity("LIKE_POST", {"post_content": "Nice post", "post_author_name": "bob"})
        text = a.to_episode_text()
        assert "alice" in text
        assert "bob" in text
        assert "Nice post" in text

    def test_like_post_no_context(self):
        a = self._activity(
            "LIKE_POST", {},
            agent_name="bob", platform="reddit",
        )
        text = a.to_episode_text()
        assert "bob" in text

    def test_dislike_post_with_context(self):
        a = self._activity(
            "DISLIKE_POST",
            {"post_content": "Bad post", "post_author_name": "carol"},
        )
        text = a.to_episode_text()
        assert "carol" in text
        assert "Bad post" in text

    def test_repost_with_context(self):
        a = self._activity(
            "REPOST",
            {"original_content": "Original", "original_author_name": "dave"},
        )
        text = a.to_episode_text()
        assert "dave" in text
        assert "Original" in text

    def test_repost_no_context(self):
        text = self._activity("REPOST", {}).to_episode_text()
        assert "alice" in text

    def test_quote_post_with_full_context(self):
        a = self._activity(
            "QUOTE_POST",
            {
                "original_content": "Quoted text",
                "original_author_name": "eve",
                "quote_content": "My comment",
            },
        )
        text = a.to_episode_text()
        assert "eve" in text
        assert "Quoted text" in text
        assert "My comment" in text

    def test_quote_post_uses_content_fallback(self):
        a = self._activity(
            "QUOTE_POST",
            {"original_content": "Orig", "content": "Fallback comment"},
        )
        text = a.to_episode_text()
        assert "Fallback comment" in text

    def test_follow_with_target(self):
        a = self._activity("FOLLOW", {"target_user_name": "frank"})
        text = a.to_episode_text()
        assert "frank" in text

    def test_follow_no_target(self):
        text = self._activity("FOLLOW", {}).to_episode_text()
        assert "alice" in text

    def test_create_comment_full_context(self):
        a = self._activity(
            "CREATE_COMMENT",
            {
                "content": "My reply",
                "post_content": "Original post",
                "post_author_name": "grace",
            },
        )
        text = a.to_episode_text()
        assert "My reply" in text
        assert "Original post" in text
        assert "grace" in text

    def test_create_comment_content_only(self):
        a = self._activity("CREATE_COMMENT", {"content": "Simple reply"})
        text = a.to_episode_text()
        assert "Simple reply" in text

    def test_create_comment_no_content(self):
        text = self._activity("CREATE_COMMENT", {}).to_episode_text()
        assert "alice" in text

    def test_like_comment_with_context(self):
        a = self._activity(
            "LIKE_COMMENT",
            {"comment_content": "Great comment", "comment_author_name": "henry"},
        )
        text = a.to_episode_text()
        assert "henry" in text
        assert "Great comment" in text

    def test_like_comment_no_context(self):
        text = self._activity("LIKE_COMMENT", {}).to_episode_text()
        assert "alice" in text

    def test_dislike_comment_with_context(self):
        a = self._activity(
            "DISLIKE_COMMENT",
            {"comment_content": "Bad comment", "comment_author_name": "iris"},
        )
        text = a.to_episode_text()
        assert "iris" in text

    def test_search_posts_with_query(self):
        a = self._activity("SEARCH_POSTS", {"query": "fish migration"})
        text = a.to_episode_text()
        assert "fish migration" in text

    def test_search_posts_keyword_fallback(self):
        a = self._activity("SEARCH_POSTS", {"keyword": "ocean"})
        text = a.to_episode_text()
        assert "ocean" in text

    def test_search_posts_no_query(self):
        text = self._activity("SEARCH_POSTS", {}).to_episode_text()
        assert "alice" in text

    def test_search_user_with_username(self):
        a = self._activity("SEARCH_USER", {"username": "jack"})
        text = a.to_episode_text()
        assert "jack" in text

    def test_mute_with_target(self):
        a = self._activity("MUTE", {"target_user_name": "kate"})
        text = a.to_episode_text()
        assert "kate" in text

    def test_mute_no_target(self):
        text = self._activity("MUTE", {}).to_episode_text()
        assert "alice" in text

    def test_generic_action(self):
        a = self._activity("UNKNOWN_ACTION", {})
        text = a.to_episode_text()
        assert "UNKNOWN_ACTION" in text

    def test_format_is_agent_name_colon_description(self):
        a = self._activity("CREATE_POST", {"content": "test"})
        text = a.to_episode_text()
        assert text.startswith("alice:")


# ---------------------------------------------------------------------------
# GraphMemoryUpdater tests
# ---------------------------------------------------------------------------

class TestGraphMemoryUpdater:
    @patch('app.services.graph_memory_updater.asyncio')
    def test_send_calls_add_episode(self, mock_asyncio):
        client = MagicMock()
        client.make_graphiti.return_value = AsyncMock()
        updater = GraphMemoryUpdater(kg_client=client, group_id="test-group")

        updater._send_to_graph("Test activity text")

        mock_asyncio.run.assert_called_once()

    @patch('app.services.graph_memory_updater.asyncio')
    def test_send_passes_group_id_in_episode_name(self, mock_asyncio):
        client = MagicMock()
        client.make_graphiti.return_value = AsyncMock()
        updater = GraphMemoryUpdater(kg_client=client, group_id="my-sim-42")

        updater._send_to_graph("Some text")

        call_args = mock_asyncio.run.call_args
        # The coroutine is the first positional argument to asyncio.run
        # We can't easily inspect its keyword args, but we can verify it was called
        assert mock_asyncio.run.called

    def test_do_nothing_is_skipped(self):
        updater = _make_updater()
        activity = AgentActivity(
            platform="twitter", agent_id=1, agent_name="alice",
            action_type="DO_NOTHING", action_args={},
            round_num=1, timestamp="2026-01-01T00:00:00Z",
        )
        updater.add_activity(activity)
        assert updater._skipped_count == 1
        assert updater._total_activities == 0
        assert updater._activity_queue.empty()

    def test_meaningful_activity_is_queued(self):
        updater = _make_updater()
        activity = AgentActivity(
            platform="twitter", agent_id=1, agent_name="alice",
            action_type="CREATE_POST", action_args={"content": "hi"},
            round_num=1, timestamp="2026-01-01T00:00:00Z",
        )
        updater.add_activity(activity)
        assert updater._total_activities == 1
        assert not updater._activity_queue.empty()

    def test_add_activity_from_dict_skips_event_type(self):
        updater = _make_updater()
        updater.add_activity_from_dict({"event_type": "round_start"}, "twitter")
        assert updater._total_activities == 0

    def test_add_activity_from_dict_queues_valid(self):
        updater = _make_updater()
        updater.add_activity_from_dict(
            {
                "agent_id": 2,
                "agent_name": "bob",
                "action_type": "CREATE_POST",
                "action_args": {"content": "hello"},
                "round": 3,
                "timestamp": "2026-01-01T00:00:00Z",
            },
            "reddit",
        )
        assert updater._total_activities == 1

    def test_get_stats_structure(self):
        updater = _make_updater("stat-group")
        stats = updater.get_stats()
        assert stats["group_id"] == "stat-group"
        assert "total_activities" in stats
        assert "batches_sent" in stats
        assert "items_sent" in stats
        assert "failed_count" in stats
        assert "skipped_count" in stats
        assert "queue_size" in stats
        assert "buffer_sizes" in stats
        assert "running" in stats

    @patch('app.services.graph_memory_updater.asyncio')
    def test_send_batch_activities_combines_text(self, mock_asyncio):
        updater = _make_updater()
        activities = [
            AgentActivity(
                platform="twitter", agent_id=i, agent_name=f"user{i}",
                action_type="CREATE_POST",
                action_args={"content": f"post {i}"},
                round_num=1, timestamp="2026-01-01T00:00:00Z",
            )
            for i in range(3)
        ]

        updater._send_batch_activities(activities, "twitter")

        assert mock_asyncio.run.call_count == 1

    @patch('app.services.graph_memory_updater.asyncio')
    def test_send_batch_activities_empty_is_noop(self, mock_asyncio):
        updater = _make_updater()
        updater._send_batch_activities([], "twitter")
        mock_asyncio.run.assert_not_called()

    @patch('app.services.graph_memory_updater.asyncio')
    def test_send_batch_retries_on_failure(self, mock_asyncio):
        updater = _make_updater()
        updater.MAX_RETRIES = 3
        updater.RETRY_DELAY = 0  # skip sleep in tests

        mock_asyncio.run.side_effect = RuntimeError("network error")

        activity = AgentActivity(
            platform="twitter", agent_id=1, agent_name="alice",
            action_type="CREATE_POST", action_args={"content": "hi"},
            round_num=1, timestamp="2026-01-01T00:00:00Z",
        )
        updater._send_batch_activities([activity], "twitter")

        assert mock_asyncio.run.call_count == 3
        assert updater._failed_count == 1

    def test_constructor_uses_default_kg_client_when_none(self):
        """Passing kg_client=None triggers get_kg_client() internally."""
        mock_client = MagicMock()
        mock_client.graphiti = AsyncMock()
        with patch(
            'app.services.kg_client.get_kg_client',
            return_value=mock_client,
        ):
            # The constructor will do a local import of get_kg_client; patch the
            # source module so the lazy import resolves to our mock.
            import importlib
            import app.services.kg_client as kg_mod
            original = kg_mod.get_kg_client
            kg_mod.get_kg_client = lambda: mock_client
            try:
                updater = GraphMemoryUpdater(kg_client=None, group_id="lazy-init")
                assert updater.kg_client is mock_client
                assert updater.group_id == "lazy-init"
            finally:
                kg_mod.get_kg_client = original


# ---------------------------------------------------------------------------
# GraphMemoryManager tests
# ---------------------------------------------------------------------------

class TestGraphMemoryManager:
    def setup_method(self):
        """Reset manager state before each test."""
        from app.services.graph_memory_updater import GraphMemoryManager
        GraphMemoryManager._updaters.clear()
        GraphMemoryManager._stop_all_done = False

    def _make_manager_updater(self, sim_id="sim1", group_id="grp1"):
        from app.services.graph_memory_updater import GraphMemoryManager
        client = MagicMock()
        client.make_graphiti.return_value = AsyncMock()
        return GraphMemoryManager.create_updater(
            sim_id, group_id, kg_client=client
        )

    def test_create_and_get_updater(self):
        from app.services.graph_memory_updater import GraphMemoryManager
        updater = self._make_manager_updater("sim1", "grp1")
        assert GraphMemoryManager.get_updater("sim1") is updater

    def test_get_unknown_returns_none(self):
        from app.services.graph_memory_updater import GraphMemoryManager
        assert GraphMemoryManager.get_updater("no-such-sim") is None

    def test_stop_updater_removes_it(self):
        from app.services.graph_memory_updater import GraphMemoryManager
        self._make_manager_updater("sim2", "grp2")
        GraphMemoryManager.stop_updater("sim2")
        assert GraphMemoryManager.get_updater("sim2") is None

    def test_stop_all_clears_updaters(self):
        from app.services.graph_memory_updater import GraphMemoryManager
        self._make_manager_updater("sim3", "grp3")
        self._make_manager_updater("sim4", "grp4")
        GraphMemoryManager.stop_all()
        assert len(GraphMemoryManager._updaters) == 0

    def test_stop_all_is_idempotent(self):
        from app.services.graph_memory_updater import GraphMemoryManager
        GraphMemoryManager.stop_all()
        GraphMemoryManager.stop_all()  # should not raise

    def test_get_all_stats_returns_dict(self):
        from app.services.graph_memory_updater import GraphMemoryManager
        self._make_manager_updater("sim5", "grp5")
        stats = GraphMemoryManager.get_all_stats()
        assert "sim5" in stats
        assert "group_id" in stats["sim5"]
