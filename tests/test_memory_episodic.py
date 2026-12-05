"""Tests for episodic memory: FTS5 retrieval, Chinese search, context segments."""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from hermes_lite.errors import MemoryError_
from hermes_lite.memory.episodic import EpisodicStore, SearchHit


class EpisodicStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.db_path = self.dir / "sessions.db"
        self.store = EpisodicStore(self.db_path)
        self.addCleanup(self.store.close)

    # -- schema / persistence ------------------------------------------
    def test_schema_uses_trigram_fts_linked_by_rowid(self) -> None:
        self.assertEqual(self.store.fts_mode, "trigram")
        row = self.store._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertIn("trigram", row["sql"].lower())

        message_id = self.store.add_message("s1", "user", "我们约定用 Python 3.13 和 unittest")
        fts_row = self.store._conn.execute(
            "SELECT rowid, content FROM messages_fts WHERE rowid = ?", (message_id,)
        ).fetchone()
        self.assertIsNotNone(fts_row)
        self.assertEqual(fts_row["rowid"], message_id)
        self.assertEqual(fts_row["content"], "我们约定用 Python 3.13 和 unittest")

    def test_messages_persist_across_reopen(self) -> None:
        message_id = self.store.add_message("s1", "user", "重启后还要记得")
        self.assertIsInstance(message_id, int)
        self.store.close()

        reopened = EpisodicStore(self.db_path)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.stats()["messages"], 1)
        self.assertTrue(reopened.search("记得"))
        self.assertEqual(reopened.recent("s1", 1)[0]["content"], "重启后还要记得")

    def test_missing_parent_directory_is_created(self) -> None:
        nested = self.dir / "deep" / "nested" / "sessions.db"
        store = EpisodicStore(nested)
        self.addCleanup(store.close)
        self.assertTrue(nested.exists())
        store.add_message("s1", "user", "目录自动创建")
        self.assertEqual(store.stats()["messages"], 1)

    def test_fts_index_is_rebuilt_when_missing_rows_are_detected(self) -> None:
        self.store.add_message("s1", "user", "需要重建索引的约定")
        self.store.close()
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("DELETE FROM messages_fts")
            conn.commit()
        finally:
            conn.close()

        repaired = EpisodicStore(self.db_path)
        self.addCleanup(repaired.close)
        self.assertEqual(repaired.stats()["messages"], 1)
        self.assertTrue(repaired.search("约定"))

    # -- Chinese retrieval ---------------------------------------------
    def test_two_character_chinese_query_hits_via_like_fallback(self) -> None:
        message_id = self.store.add_message(
            "s1", "user", "我们约定用 Python 3.13 和 unittest"
        )
        hits = self.store.search("约定")
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertIsInstance(hit, SearchHit)
        self.assertEqual(hit.id, message_id)
        self.assertEqual(hit.session_id, "s1")
        self.assertEqual(hit.role, "user")
        self.assertGreater(hit.score, 0.0)
        self.assertIn("【约定】", hit.snippet)

    def test_trigram_query_handles_chinese_phrase(self) -> None:
        self.store.add_message("s1", "user", "我们约定用 Python 3.13 和 unittest")
        self.store.add_message("s1", "assistant", "已记录，后续都按这个约定执行。")
        hits = self.store.search("约定用")
        self.assertTrue(hits)
        self.assertTrue(any("约定用" in h.snippet.replace("【", "").replace("】", "") for h in hits))

    def test_context_segments_have_head_hit_and_tail(self) -> None:
        self.store.add_message("s1", "user", "第一条消息", ts="2024-01-01T00:00:00+00:00")
        self.store.add_message(
            "s1", "assistant", "我们约定用 Python 3.13", ts="2024-01-01T00:00:01+00:00"
        )
        self.store.add_message("s1", "user", "第三条消息", ts="2024-01-01T00:00:02+00:00")
        self.store.add_message("s1", "assistant", "第四条消息", ts="2024-01-01T00:00:03+00:00")

        hit = self.store.search("约定")[0]
        self.assertEqual(len(hit.segments), 3)
        self.assertTrue(hit.segments[0].startswith("[开头]"))
        self.assertIn("第一条消息", hit.segments[0])
        self.assertIn("我们约定用", hit.segments[0])
        self.assertTrue(hit.segments[1].startswith("[命中]"))
        self.assertEqual(hit.segments[1], hit.snippet)
        self.assertIn("【约定】", hit.segments[1])
        self.assertTrue(hit.segments[2].startswith("[结尾]"))
        self.assertIn("第三条消息", hit.segments[2])
        self.assertIn("第四条消息", hit.segments[2])

    def test_snippet_shows_about_120_chars_on_each_side(self) -> None:
        content = "甲" * 300 + "目标词" + "乙" * 300
        self.store.add_message("s1", "user", content)
        hit = self.store.search("目标词")[0]
        self.assertTrue(hit.snippet.startswith("[命中] …"))
        self.assertTrue(hit.snippet.endswith("…"))
        self.assertIn("【目标词】", hit.snippet)
        # 120 before + hit + 120 after + label and ellipses, nowhere near 600.
        self.assertLess(len(hit.snippet), 300)

    # -- query hardening ------------------------------------------------
    def test_special_character_queries_do_not_raise(self) -> None:
        self.store.add_message("s1", "user", "glob * pattern")
        self.store.add_message("s1", "assistant", 'he said "quoted" words')
        self.store.add_message("s1", "user", "use AND to combine")
        self.store.add_message("s1", "assistant", "100% done_ok!")
        self.store.add_message("s1", "user", "path C:\\temp\\x")

        queries = ["*", '"', "AND", "OR", "NOT", "%", "_", "\\", "NEAR(", "100%", "done_ok", 'a"b']
        for query in queries:
            with self.subTest(query=query):
                hits = self.store.search(query)
                self.assertIsInstance(hits, list)
        self.assertTrue(self.store.search("*"))
        self.assertTrue(self.store.search("AND"))
        self.assertTrue(self.store.search("%"))
        self.assertTrue(self.store.search("_"))

    def test_empty_query_returns_nothing(self) -> None:
        self.store.add_message("s1", "user", "有内容")
        self.assertEqual(self.store.search(""), [])
        self.assertEqual(self.store.search("   "), [])

    # -- filters and boundaries ----------------------------------------
    def test_session_filter_is_applied(self) -> None:
        self.store.add_message("s1", "user", "共同话题经过约定")
        self.store.add_message("s2", "user", "共同话题经过约定")
        hits = self.store.search("约定", session_id="s2")
        self.assertTrue(hits)
        self.assertTrue(all(hit.session_id == "s2" for hit in hits))
        self.assertEqual(len(hits), 1)

    def test_limit_boundaries(self) -> None:
        for index in range(3):
            self.store.add_message("s1", "user", f"约定 {index}")
        self.assertEqual(self.store.search("约定", limit=0), [])
        self.assertEqual(self.store.search("约定", limit=-2), [])
        self.assertEqual(len(self.store.search("约定", limit=1)), 1)
        self.assertEqual(len(self.store.search("约定", limit=100)), 3)

    def test_window_zero_keeps_only_hit_segment(self) -> None:
        self.store.add_message("s1", "user", "约定")
        self.store.add_message("s1", "assistant", "收到")
        hit = self.store.search("约定", window=0)[0]
        self.assertEqual(len(hit.segments), 1)
        self.assertTrue(hit.segments[0].startswith("[命中]"))

    def test_recent_returns_last_n_in_ascending_id_order(self) -> None:
        ids = [self.store.add_message("s1", "user", f"消息 {i}") for i in range(5)]
        rows = self.store.recent("s1", 3)
        self.assertEqual([row["id"] for row in rows], ids[-3:])
        self.assertEqual([row["id"] for row in self.store.recent("s1", 0)], [])
        self.assertEqual(self.store.recent("missing", 3), [])

    # -- sessions / stats ----------------------------------------------
    def test_sessions_are_ordered_by_last_timestamp(self) -> None:
        self.store.add_message("s1", "user", "旧会话", ts="2024-01-01T00:00:00+00:00")
        self.store.add_message("s1", "assistant", "旧会话回复", ts="2024-01-01T00:00:01+00:00")
        self.store.add_message("s2", "user", "新会话", ts="2024-02-01T00:00:00+00:00")
        self.store.add_message("s3", "user", "同时间但更晚的会话", ts="2024-02-01T00:00:00+00:00")

        sessions = self.store.sessions()
        self.assertEqual([row["session_id"] for row in sessions], ["s3", "s2", "s1"])
        by_id = {row["session_id"]: row for row in sessions}
        self.assertEqual(by_id["s1"]["messages"], 2)
        self.assertEqual(by_id["s1"]["last_ts"], "2024-01-01T00:00:01+00:00")

    def test_stats_counts_messages_sessions_and_bytes(self) -> None:
        initial = self.store.stats()
        self.assertEqual(initial["messages"], 0)
        self.assertEqual(initial["sessions"], 0)
        self.store.add_message("s1", "user", "一")
        self.store.add_message("s1", "assistant", "二")
        self.store.add_message("s2", "user", "三")
        stats = self.store.stats()
        self.assertEqual(stats["messages"], 3)
        self.assertEqual(stats["sessions"], 2)
        self.assertGreater(stats["db_bytes"], 0)

    def test_ts_default_and_meta_json_roundtrip(self) -> None:
        self.store.add_message(
            "s1",
            "user",
            "带元数据",
            ts="2024-03-04T05:06:07+00:00",
            meta={"tag": "偏好", "n": 2},
        )
        row = self.store.recent("s1", 1)[0]
        self.assertEqual(row["ts"], "2024-03-04T05:06:07+00:00")
        self.assertEqual(row["meta"], {"tag": "偏好", "n": 2})

        self.store.add_message("s1", "user", "默认时间")
        default_row = self.store.recent("s1", 1)[0]
        self.assertRegex(default_row["ts"], r"^\d{4}-\d{2}-\d{2}T")

    # -- zero-LLM / concurrency / lifecycle -----------------------------
    def test_search_returns_stored_text_without_a_model(self) -> None:
        # Retrieval is pure SQL: the hit must be the original stored text, not
        # a generated summary, and no provider is needed to search.
        stored = "我们约定用 Python 3.13 和 unittest"
        self.store.add_message("s1", "user", stored)
        hit = self.store.search("约定")[0]
        self.assertEqual(hit.role, "user")
        plain = hit.segments[1].replace("【", "").replace("】", "")
        self.assertIn(stored, plain)

    def test_thread_safe_writes(self) -> None:
        errors: list[BaseException] = []

        def worker(worker_id: int) -> None:
            try:
                for index in range(10):
                    self.store.add_message(
                        f"s{worker_id % 3}", "user", f"并发消息 {worker_id}-{index}"
                    )
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(self.store.stats()["messages"], 40)
        self.assertEqual(len(self.store.search("并发消息", limit=100)), 40)

    def test_close_is_idempotent_and_closed_store_raises(self) -> None:
        self.store.add_message("s1", "user", "关闭测试")
        self.store.close()
        self.store.close()
        with self.assertRaises(MemoryError_):
            self.store.stats()

    # -- tokenizer fallbacks -------------------------------------------
    def test_bigram_fallback_when_trigram_is_unavailable(self) -> None:
        path = self.dir / "fallback_bigram.db"
        with mock.patch(
            "hermes_lite.memory.episodic._try_create_trigram", return_value=False
        ):
            store = EpisodicStore(path)
        self.addCleanup(store.close)
        self.assertEqual(store.fts_mode, "unicode61_bigram")
        store.add_message("s1", "user", "我们约定用 Python 3.13 和 unittest")
        self.assertTrue(store.search("约定"))
        self.assertTrue(store.search("约定用"))

    def test_like_only_fallback_when_fts5_is_unavailable(self) -> None:
        path = self.dir / "fallback_like.db"
        with mock.patch(
            "hermes_lite.memory.episodic._try_create_trigram", return_value=False
        ), mock.patch(
            "hermes_lite.memory.episodic._try_create_bigram", return_value=False
        ):
            store = EpisodicStore(path)
        self.addCleanup(store.close)
        self.assertEqual(store.fts_mode, "like")
        store.add_message("s1", "user", "我们约定用 Python 3.13 和 unittest")
        hits = store.search("约定")
        self.assertTrue(hits)
        self.assertIn("【约定】", hits[0].snippet)


if __name__ == "__main__":
    unittest.main()
