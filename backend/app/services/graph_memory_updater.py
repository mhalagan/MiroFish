"""
Graph Memory Updater Service

Persists agent simulation actions back into the knowledge graph so the
Report Agent can query them.  Replaces the Zep-based
``zep_graph_memory_updater.py`` while keeping the full AgentActivity logic
intact.
"""

import asyncio
import time
import threading
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from datetime import datetime, timezone
from queue import Queue, Empty

from graphiti_core.nodes import EpisodeType

from ..utils.logger import get_logger
from ..utils.locale import get_locale, set_locale
from .ontology_registry import get_default_ontology

logger = get_logger('mirofish.graph_memory_updater')


@dataclass
class AgentActivity:
    """Agent activity record."""
    platform: str           # twitter / reddit
    agent_id: int
    agent_name: str
    action_type: str        # CREATE_POST, LIKE_POST, etc.
    action_args: Dict[str, Any]
    round_num: int
    timestamp: str

    def to_episode_text(self) -> str:
        """Convert the activity to a natural-language text description.

        Uses a plain ``agent_name: description`` format so the knowledge graph
        can extract entities and relationships without simulation-specific
        prefixes biasing extraction.
        """
        action_descriptions = {
            "CREATE_POST": self._describe_create_post,
            "LIKE_POST": self._describe_like_post,
            "DISLIKE_POST": self._describe_dislike_post,
            "REPOST": self._describe_repost,
            "QUOTE_POST": self._describe_quote_post,
            "FOLLOW": self._describe_follow,
            "CREATE_COMMENT": self._describe_create_comment,
            "LIKE_COMMENT": self._describe_like_comment,
            "DISLIKE_COMMENT": self._describe_dislike_comment,
            "SEARCH_POSTS": self._describe_search,
            "SEARCH_USER": self._describe_search_user,
            "MUTE": self._describe_mute,
        }

        describe_func = action_descriptions.get(self.action_type, self._describe_generic)
        description = describe_func()

        return f"{self.agent_name}: {description}"

    def _describe_create_post(self) -> str:
        content = self.action_args.get("content", "")
        if content:
            return f"发布了一条帖子：「{content}」"
        return "发布了一条帖子"

    def _describe_like_post(self) -> str:
        """点赞帖子 - 包含帖子原文和作者信息"""
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")

        if post_content and post_author:
            return f"点赞了{post_author}的帖子：「{post_content}」"
        elif post_content:
            return f"点赞了一条帖子：「{post_content}」"
        elif post_author:
            return f"点赞了{post_author}的一条帖子"
        return "点赞了一条帖子"

    def _describe_dislike_post(self) -> str:
        """踩帖子 - 包含帖子原文和作者信息"""
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")

        if post_content and post_author:
            return f"踩了{post_author}的帖子：「{post_content}」"
        elif post_content:
            return f"踩了一条帖子：「{post_content}」"
        elif post_author:
            return f"踩了{post_author}的一条帖子"
        return "踩了一条帖子"

    def _describe_repost(self) -> str:
        """转发帖子 - 包含原帖内容和作者信息"""
        original_content = self.action_args.get("original_content", "")
        original_author = self.action_args.get("original_author_name", "")

        if original_content and original_author:
            return f"转发了{original_author}的帖子：「{original_content}」"
        elif original_content:
            return f"转发了一条帖子：「{original_content}」"
        elif original_author:
            return f"转发了{original_author}的一条帖子"
        return "转发了一条帖子"

    def _describe_quote_post(self) -> str:
        """引用帖子 - 包含原帖内容、作者信息和引用评论"""
        original_content = self.action_args.get("original_content", "")
        original_author = self.action_args.get("original_author_name", "")
        quote_content = self.action_args.get("quote_content", "") or self.action_args.get("content", "")

        base = ""
        if original_content and original_author:
            base = f"引用了{original_author}的帖子「{original_content}」"
        elif original_content:
            base = f"引用了一条帖子「{original_content}」"
        elif original_author:
            base = f"引用了{original_author}的一条帖子"
        else:
            base = "引用了一条帖子"

        if quote_content:
            base += f"，并评论道：「{quote_content}」"
        return base

    def _describe_follow(self) -> str:
        """关注用户 - 包含被关注用户的名称"""
        target_user_name = self.action_args.get("target_user_name", "")

        if target_user_name:
            return f"关注了用户「{target_user_name}」"
        return "关注了一个用户"

    def _describe_create_comment(self) -> str:
        """发表评论 - 包含评论内容和所评论的帖子信息"""
        content = self.action_args.get("content", "")
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")

        if content:
            if post_content and post_author:
                return f"在{post_author}的帖子「{post_content}」下评论道：「{content}」"
            elif post_content:
                return f"在帖子「{post_content}」下评论道：「{content}」"
            elif post_author:
                return f"在{post_author}的帖子下评论道：「{content}」"
            return f"评论道：「{content}」"
        return "发表了评论"

    def _describe_like_comment(self) -> str:
        """点赞评论 - 包含评论内容和作者信息"""
        comment_content = self.action_args.get("comment_content", "")
        comment_author = self.action_args.get("comment_author_name", "")

        if comment_content and comment_author:
            return f"点赞了{comment_author}的评论：「{comment_content}」"
        elif comment_content:
            return f"点赞了一条评论：「{comment_content}」"
        elif comment_author:
            return f"点赞了{comment_author}的一条评论"
        return "点赞了一条评论"

    def _describe_dislike_comment(self) -> str:
        """踩评论 - 包含评论内容和作者信息"""
        comment_content = self.action_args.get("comment_content", "")
        comment_author = self.action_args.get("comment_author_name", "")

        if comment_content and comment_author:
            return f"踩了{comment_author}的评论：「{comment_content}」"
        elif comment_content:
            return f"踩了一条评论：「{comment_content}」"
        elif comment_author:
            return f"踩了{comment_author}的一条评论"
        return "踩了一条评论"

    def _describe_search(self) -> str:
        """搜索帖子 - 包含搜索关键词"""
        query = self.action_args.get("query", "") or self.action_args.get("keyword", "")
        return f"搜索了「{query}」" if query else "进行了搜索"

    def _describe_search_user(self) -> str:
        """搜索用户 - 包含搜索关键词"""
        query = self.action_args.get("query", "") or self.action_args.get("username", "")
        return f"搜索了用户「{query}」" if query else "搜索了用户"

    def _describe_mute(self) -> str:
        """屏蔽用户 - 包含被屏蔽用户的名称"""
        target_user_name = self.action_args.get("target_user_name", "")

        if target_user_name:
            return f"屏蔽了用户「{target_user_name}」"
        return "屏蔽了一个用户"

    def _describe_generic(self) -> str:
        return f"执行了{self.action_type}操作"


class GraphMemoryUpdater:
    """Knowledge-graph memory updater for simulation activities.

    Replaces :class:`ZepGraphMemoryUpdater`.  Monitors agent actions produced
    during a simulation, batches them by platform, and ingests them into the
    Graphiti knowledge graph so the Report Agent can query them later.
    """

    # Batch send size (per platform)
    BATCH_SIZE = 5

    # Platform display names for log messages
    PLATFORM_DISPLAY_NAMES = {
        'twitter': '世界1',
        'reddit': '世界2',
    }

    # Minimum interval between sends (seconds)
    SEND_INTERVAL = 0.5

    # Retry configuration
    MAX_RETRIES = 3
    RETRY_DELAY = 2  # seconds

    def __init__(self, kg_client=None, group_id: str = ""):
        """Initialise the updater.

        Args:
            kg_client: A :class:`KGClient` instance (or any object with a
                ``.graphiti`` attribute).  When *None* the shared singleton is
                created automatically.
            group_id: Graphiti group / namespace identifier for this
                simulation run.
        """
        if kg_client is None:
            from .kg_client import get_kg_client
            kg_client = get_kg_client()

        self.kg_client = kg_client
        self.group_id = group_id

        # Activity queue
        self._activity_queue: Queue = Queue()

        # Per-platform buffers — accumulate up to BATCH_SIZE before sending
        self._platform_buffers: Dict[str, List[AgentActivity]] = {
            'twitter': [],
            'reddit': [],
        }
        self._buffer_lock = threading.Lock()

        # Control flags
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

        # Counters
        self._total_activities = 0    # added to queue
        self._total_sent = 0          # batches successfully sent
        self._total_items_sent = 0    # individual items successfully sent
        self._failed_count = 0        # batches that failed all retries
        self._skipped_count = 0       # DO_NOTHING activities

        logger.info(
            f"GraphMemoryUpdater initialised: group_id={group_id!r}, "
            f"batch_size={self.BATCH_SIZE}"
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        """Start the background worker thread."""
        if self._running:
            return

        current_locale = get_locale()

        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            args=(current_locale,),
            daemon=True,
            name=f"GraphMemoryUpdater-{self.group_id[:8]}",
        )
        self._worker_thread.start()
        logger.info(f"GraphMemoryUpdater started: group_id={self.group_id!r}")

    def stop(self):
        """Stop the background worker thread, flushing any remaining items."""
        self._running = False

        self._flush_remaining()

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=10)

        logger.info(
            f"GraphMemoryUpdater stopped: group_id={self.group_id!r}, "
            f"total_activities={self._total_activities}, "
            f"batches_sent={self._total_sent}, "
            f"items_sent={self._total_items_sent}, "
            f"failed={self._failed_count}, "
            f"skipped={self._skipped_count}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_activity(self, activity: AgentActivity):
        """Enqueue an agent activity for ingestion.

        DO_NOTHING activities are silently skipped.
        """
        if activity.action_type == "DO_NOTHING":
            self._skipped_count += 1
            return

        self._activity_queue.put(activity)
        self._total_activities += 1
        logger.debug(
            f"Queued activity: {activity.agent_name} - {activity.action_type}"
        )

    def add_activity_from_dict(self, data: Dict[str, Any], platform: str):
        """Create and enqueue an :class:`AgentActivity` from a raw dict.

        Args:
            data: Parsed row from an ``actions.jsonl`` file.
            platform: Platform name (``twitter`` / ``reddit``).
        """
        if "event_type" in data:
            return

        activity = AgentActivity(
            platform=platform,
            agent_id=data.get("agent_id", 0),
            agent_name=data.get("agent_name", ""),
            action_type=data.get("action_type", ""),
            action_args=data.get("action_args", {}),
            round_num=data.get("round", 0),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
        )

        self.add_activity(activity)

    def get_stats(self) -> Dict[str, Any]:
        """Return runtime statistics."""
        with self._buffer_lock:
            buffer_sizes = {p: len(b) for p, b in self._platform_buffers.items()}

        return {
            "group_id": self.group_id,
            "batch_size": self.BATCH_SIZE,
            "total_activities": self._total_activities,
            "batches_sent": self._total_sent,
            "items_sent": self._total_items_sent,
            "failed_count": self._failed_count,
            "skipped_count": self._skipped_count,
            "queue_size": self._activity_queue.qsize(),
            "buffer_sizes": buffer_sizes,
            "running": self._running,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_platform_display_name(self, platform: str) -> str:
        return self.PLATFORM_DISPLAY_NAMES.get(platform.lower(), platform)

    def _worker_loop(self, locale: str = 'zh'):
        """Background loop — drains the queue and sends batches."""
        set_locale(locale)
        while self._running or not self._activity_queue.empty():
            try:
                try:
                    activity = self._activity_queue.get(timeout=1)

                    platform = activity.platform.lower()
                    with self._buffer_lock:
                        if platform not in self._platform_buffers:
                            self._platform_buffers[platform] = []
                        self._platform_buffers[platform].append(activity)

                        if len(self._platform_buffers[platform]) >= self.BATCH_SIZE:
                            batch = self._platform_buffers[platform][:self.BATCH_SIZE]
                            self._platform_buffers[platform] = (
                                self._platform_buffers[platform][self.BATCH_SIZE:]
                            )
                            self._send_batch_activities(batch, platform)
                            time.sleep(self.SEND_INTERVAL)

                except Empty:
                    pass

            except Exception as e:
                logger.error(f"Worker loop error: {e}")
                time.sleep(1)

    def _send_batch_activities(self, activities: List[AgentActivity], platform: str):
        """Combine a batch of activities into one episode and send to graph."""
        if not activities:
            return

        episode_texts = [a.to_episode_text() for a in activities]
        combined_text = "\n".join(episode_texts)

        for attempt in range(self.MAX_RETRIES):
            try:
                self._send_to_graph(combined_text)
                self._total_sent += 1
                self._total_items_sent += len(activities)
                display_name = self._get_platform_display_name(platform)
                logger.info(
                    f"Sent {len(activities)} {display_name} activities to graph "
                    f"(group={self.group_id!r})"
                )
                logger.debug(f"Batch preview: {combined_text[:200]}…")
                return

            except Exception as e:
                if attempt < self.MAX_RETRIES - 1:
                    logger.warning(
                        f"Send failed (attempt {attempt + 1}/{self.MAX_RETRIES}): {e}"
                    )
                    time.sleep(self.RETRY_DELAY * (attempt + 1))
                else:
                    logger.error(
                        f"Send failed after {self.MAX_RETRIES} retries: {e}"
                    )
                    self._failed_count += 1

    def _send_to_graph(self, text: str):
        """Send a single text episode to the Graphiti knowledge graph.

        Creates a fresh Graphiti instance per call so the async Neo4j driver
        sockets live entirely within one event loop. This is essential
        because this method runs in a background worker thread and is called
        repeatedly — reusing a shared Graphiti would cross event loop
        boundaries and raise "attached to a different loop" errors.
        """
        from .kg_client import ensure_indices

        entity_types, _edge_types, _edge_map = get_default_ontology()

        async def _send():
            graphiti = self.kg_client.make_graphiti()
            try:
                await ensure_indices(graphiti)
                await graphiti.add_episode(
                    name=f"sim-activity-{self.group_id}",
                    episode_body=text,
                    source=EpisodeType.text,
                    reference_time=datetime.now(timezone.utc),
                    group_id=self.group_id,
                    source_description="MiroFish simulation activity",
                    entity_types=entity_types,
                )
            finally:
                await graphiti.close()

        asyncio.run(_send())

    def _flush_remaining(self):
        """Drain queue and buffers, sending any leftover activities."""
        while not self._activity_queue.empty():
            try:
                activity = self._activity_queue.get_nowait()
                platform = activity.platform.lower()
                with self._buffer_lock:
                    if platform not in self._platform_buffers:
                        self._platform_buffers[platform] = []
                    self._platform_buffers[platform].append(activity)
            except Empty:
                break

        with self._buffer_lock:
            for platform, buffer in self._platform_buffers.items():
                if buffer:
                    display_name = self._get_platform_display_name(platform)
                    logger.info(
                        f"Flushing {len(buffer)} remaining {display_name} activities"
                    )
                    self._send_batch_activities(buffer, platform)
            for platform in self._platform_buffers:
                self._platform_buffers[platform] = []


class GraphMemoryManager:
    """Manages one :class:`GraphMemoryUpdater` per simulation run.

    Drop-in replacement for :class:`ZepGraphMemoryManager`.
    """

    _updaters: Dict[str, GraphMemoryUpdater] = {}
    _lock = threading.Lock()

    @classmethod
    def create_updater(
        cls,
        simulation_id: str,
        group_id: str,
        kg_client=None,
    ) -> GraphMemoryUpdater:
        """Create (or replace) the updater for *simulation_id*.

        Args:
            simulation_id: Unique identifier for the simulation run.
            group_id: Graphiti group / namespace for this run.
            kg_client: Optional :class:`KGClient` — defaults to the shared
                singleton.
        """
        with cls._lock:
            if simulation_id in cls._updaters:
                cls._updaters[simulation_id].stop()

            updater = GraphMemoryUpdater(kg_client=kg_client, group_id=group_id)
            updater.start()
            cls._updaters[simulation_id] = updater

            logger.info(
                f"Created GraphMemoryUpdater: simulation_id={simulation_id!r}, "
                f"group_id={group_id!r}"
            )
            return updater

    @classmethod
    def get_updater(cls, simulation_id: str) -> Optional[GraphMemoryUpdater]:
        """Return the updater for *simulation_id*, or ``None``."""
        return cls._updaters.get(simulation_id)

    @classmethod
    def stop_updater(cls, simulation_id: str):
        """Stop and remove the updater for *simulation_id*."""
        with cls._lock:
            if simulation_id in cls._updaters:
                cls._updaters[simulation_id].stop()
                del cls._updaters[simulation_id]
                logger.info(
                    f"Stopped GraphMemoryUpdater: simulation_id={simulation_id!r}"
                )

    _stop_all_done = False

    @classmethod
    def stop_all(cls):
        """Stop all active updaters (idempotent)."""
        if cls._stop_all_done:
            return
        cls._stop_all_done = True

        with cls._lock:
            for simulation_id, updater in list(cls._updaters.items()):
                try:
                    updater.stop()
                except Exception as e:
                    logger.error(
                        f"Failed to stop updater {simulation_id!r}: {e}"
                    )
            cls._updaters.clear()
        logger.info("All GraphMemoryUpdaters stopped")

    @classmethod
    def get_all_stats(cls) -> Dict[str, Dict[str, Any]]:
        """Return stats for all active updaters."""
        return {
            sim_id: updater.get_stats()
            for sim_id, updater in cls._updaters.items()
        }
