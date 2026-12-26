"""Offline tests for chunked history eviction in bossbench_llm."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE_ROOT = REPO_ROOT / "environments" / "games" / "prototype"
if str(PROTOTYPE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTOTYPE_ROOT))


def _ensure_bossbench_importable() -> None:
    """Allow importing bossbench_llm when downloaded game environments are absent."""
    try:
        import bossbench  # noqa: F401
        return
    except ImportError:
        pass

    pkg = types.ModuleType("bossbench")
    pkg.__file__ = str(PROTOTYPE_ROOT / "bossbench" / "__init__.py")
    pkg.__path__ = [str(PROTOTYPE_ROOT / "bossbench")]
    sys.modules["bossbench"] = pkg

    km_spec = importlib.util.spec_from_file_location(
        "bossbench.keymouse",
        PROTOTYPE_ROOT / "bossbench" / "keymouse.py",
    )
    km_mod = importlib.util.module_from_spec(km_spec)
    sys.modules["bossbench.keymouse"] = km_mod
    km_spec.loader.exec_module(km_mod)
    pkg.keymouse = km_mod

    scope_mod = types.ModuleType("bossbench.scope")
    scope_mod.POLICY_CASES = {"terraria/king_slime": {"game": "terraria_remake"}}
    sys.modules["bossbench.scope"] = scope_mod
    pkg.scope = scope_mod

    scripted_mod = types.ModuleType("bossbench.scripted")
    scripted_mod.REPLAY_FORMAT = "bossbench/policy-replay@1"
    sys.modules["bossbench.scripted"] = scripted_mod
    pkg.scripted = scripted_mod


_ensure_bossbench_importable()

from bossbench_llm import mock_server, run as run_mod  # noqa: E402
from bossbench_llm.session import Session  # noqa: E402


def _frame_url(step: int) -> str:
    return f"data:image/jpeg;base64,FRAME{step:03d}"


def _action_reply(step: int) -> str:
    return f"<|action_start|>{step} 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"


def _is_prefix(prev_msgs: list[dict], curr_msgs: list[dict]) -> bool:
    """True when curr_msgs keeps prev_msgs[:-1] intact (KV-cache prefix reuse)."""
    prev_prefix = prev_msgs[:-1]
    return len(curr_msgs) >= len(prev_prefix) and curr_msgs[: len(prev_prefix)] == prev_prefix


class SessionHistoryEvictChunkTests(unittest.TestCase):
    def test_default_evict_chunk_preserves_fifo_sliding_window(self) -> None:
        session = Session("sys", window=3)
        self.assertEqual(session.evict_chunk, 1)
        for i in range(6):
            msgs = session.messages(_frame_url(i))
            self.assertIsNone(mock_server.check(msgs))
            session.record(_frame_url(i), _action_reply(i))
        self.assertEqual([u for u, _ in session.pairs], [_frame_url(3), _frame_url(4), _frame_url(5)])

    def test_chunked_eviction_keeps_prefix_stable_between_evictions(self) -> None:
        window = 5
        fifo = Session("sys", window=window, evict_chunk=1)
        chunked = Session("sys", window=window, evict_chunk=window)

        fifo_prev, chunked_prev = None, None
        fifo_steady_hits, chunked_steady_hits = 0, 0
        steady_steps = 0

        for step in range(20):
            url = _frame_url(step)
            reply = _action_reply(step)

            f_msgs = fifo.messages(url)
            c_msgs = chunked.messages(url)
            self.assertIsNone(mock_server.check(f_msgs))
            self.assertIsNone(mock_server.check(c_msgs))

            if step > window:
                steady_steps += 1
                if _is_prefix(fifo_prev, f_msgs):
                    fifo_steady_hits += 1
                if _is_prefix(chunked_prev, c_msgs):
                    chunked_steady_hits += 1

            fifo_prev, chunked_prev = f_msgs, c_msgs
            fifo.record(url, reply)
            chunked.record(url, reply)

        self.assertEqual(steady_steps, 14)
        self.assertEqual(fifo_steady_hits, 0)
        # Eviction happens every 5 steps (step 6, 11, 16 break prefix); 11/14 steady steps keep prefix.
        self.assertEqual(chunked_steady_hits, 11)
        self.assertEqual(len(chunked.pairs), 5)
        self.assertEqual([u for u, _ in chunked.pairs], [_frame_url(i) for i in range(15, 20)])

    def test_partial_chunk_eviction(self) -> None:
        session = Session("sys", window=5, evict_chunk=3)
        for step in range(6):
            session.record(_frame_url(step), _action_reply(step))
        # Recording step 5 pushes len to 6 (> 5), evicting 3 oldest -> keeps steps 3, 4, 5.
        self.assertEqual([u for u, _ in session.pairs], [_frame_url(3), _frame_url(4), _frame_url(5)])

    def test_evict_chunk_larger_than_window_clamps_without_error(self) -> None:
        session = Session("sys", window=3, evict_chunk=10)
        for step in range(4):
            session.record(_frame_url(step), _action_reply(step))
        self.assertEqual(len(session.pairs), 0)
        msgs = session.messages(_frame_url(4))
        self.assertIsNone(mock_server.check(msgs))
        self.assertEqual(len(msgs), 2)

    def test_window_zero_ignores_history_regardless_of_evict_chunk(self) -> None:
        session = Session("sys", window=0, evict_chunk=5)
        session.record(_frame_url(0), _action_reply(0))
        self.assertEqual(len(session.pairs), 0)
        msgs = session.messages(_frame_url(1))
        self.assertIsNone(mock_server.check(msgs))
        self.assertEqual(len(msgs), 2)

    def test_thought_flush_still_clears_pairs_and_resumes_chunking(self) -> None:
        session = Session("sys", window=3, evict_chunk=3)
        for step in range(3):
            session.record(_frame_url(step), _action_reply(step))
        session.record(_frame_url(3), f"<|thought_start|>dodge left<|thought_end|>{_action_reply(3)}")
        self.assertEqual(session.flushes, 1)
        self.assertEqual(session.thought, "dodge left")
        self.assertEqual([u for u, _ in session.pairs], [_frame_url(3)])

        for step in (4, 5, 6):
            session.record(_frame_url(step), _action_reply(step))
        # Step 6 pushes len to 4 (> 3), evicting 3 -> keeps step 6 only.
        self.assertEqual([u for u, _ in session.pairs], [_frame_url(6)])

    def test_invalid_evict_chunk_raises(self) -> None:
        for bad in (0, -1, -5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Session("sys", window=5, evict_chunk=bad)


class RunCliHistoryEvictChunkTests(unittest.TestCase):
    def test_main_rejects_invalid_history_evict_chunk_before_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                run_mod.main([
                    "--case", "terraria/king_slime",
                    "--policy", "noop",
                    "--history-evict-chunk", "0",
                    "--out", tmp,
                ])
            self.assertIn("--history-evict-chunk must be >= 1", str(ctx.exception))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_main_passes_history_evict_chunk_to_run_episode(self) -> None:
        captured: list[int] = []

        def fake_run_episode(case_id, seed, options, args, policy, out_dir):
            captured.append(args.history_evict_chunk)
            return {
                "case_id": case_id,
                "seed": seed,
                "status": "finished",
                "outcome": "win",
                "win": True,
                "boss_damage": 1.0,
                "seconds": 1.0,
                "decisions": 1,
                "format_errors": 0,
                "bare": 0,
                "unbound_keys": 0,
                "lag_packets": 0,
            }

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(run_mod.envs, "game_of", return_value="terraria_remake"),
                mock.patch.object(run_mod, "run_episode", side_effect=fake_run_episode),
            ):
                rc = run_mod.main([
                    "--case", "terraria/king_slime",
                    "--policy", "noop",
                    "--history", "5",
                    "--history-evict-chunk", "5",
                    "--out", tmp,
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(captured, [5])

    def test_run_episode_wires_history_evict_chunk_and_records_metadata(self) -> None:
        seen_message_counts: list[int] = []

        class FakeGame:
            def __init__(self) -> None:
                self.packets: list[str] = []
                self.step_idx = 0

            def reset(self, seed, options):
                return "obs0", {"t": 0.0}

            def provenance(self):
                return {"rules": "test", "route": "test", "native_hz": 60, "max_seconds": 10}

            def step(self, parsed):
                self.step_idx += 1
                self.packets.append(parsed.packet or "")
                return f"obs{self.step_idx}", False, {"t": self.step_idx * 0.2}

            def noop(self):
                return self.step(type("P", (), {"packet": ""})())

            def result(self):
                return {"outcome": "timeout", "win": False, "boss_damage": 0.0, "seconds": 1.4}

            def replay(self):
                return {"final_hash": "deadbeef", "source_sha256": {}}

            def close(self):
                pass

        class RecordingPolicy:
            def act(self, messages, turn):
                seen_message_counts.append(len(messages))
                return _action_reply(turn["index"]), {"finish_reason": "stop"}

            def describe(self):
                return {"policy": "recording"}

        args = types.SimpleNamespace(
            format="lumine",
            lang="en",
            thinking=False,
            counters=False,
            save_frames=False,
            image_size="native",
            jpeg_quality=90,
            max_steps=8,
            history=4,
            history_evict_chunk=4,
            user_text=None,
            lenient=False,
            no_bare=False,
            time="paused",
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ep"
            with (
                mock.patch.object(run_mod.envs, "game_of", return_value="terraria_remake"),
                mock.patch.object(run_mod.envs, "open_game", return_value=FakeGame()),
                mock.patch.object(run_mod.prompting, "mouse_kind", return_value="none"),
                mock.patch.object(run_mod.prompting, "system_prompt", return_value="sys"),
                mock.patch.object(run_mod.prompting, "lumine_keys", return_value=()),
                mock.patch.object(
                    run_mod.frames,
                    "encode",
                    side_effect=lambda obs, size, q: (b"jpg", f"data:image/jpeg;base64,{obs}"),
                ),
            ):
                episode = run_mod.run_episode(
                    "terraria/king_slime", 1, {"tier": "easy"}, args, RecordingPolicy(), out_dir
                )

            self.assertEqual(episode["status"], "collector_cut")
            self.assertEqual(episode["history"], 4)
            self.assertEqual(episode["history_evict_chunk"], 4)
            saved = json.loads((out_dir / "episode.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["history_evict_chunk"], 4)
            # With window=4, evict_chunk=4:
            # steps 0..4 send 2, 4, 6, 8, 10 msgs (pairs 0..4); step 4 record evicts 4 -> 1 pair;
            # steps 5..7 send 4, 6, 8 msgs (pairs 1, 2, 3).
            self.assertEqual(seen_message_counts, [2, 4, 6, 8, 10, 4, 6, 8])


if __name__ == "__main__":
    unittest.main()
