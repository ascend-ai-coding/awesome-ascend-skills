import importlib.util
import os
import threading
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).parent.parent / "scripts" / "tcpstore_probe.py"
SPEC = importlib.util.spec_from_file_location("tcpstore_probe", MODULE_PATH)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class FakeStore:
    def __init__(self):
        self.data = {}
        self.condition = threading.Condition()

    def set(self, key, value):
        with self.condition:
            self.data[key] = value
            self.condition.notify_all()

    def get(self, key):
        with self.condition:
            if not self.condition.wait_for(lambda: key in self.data, timeout=2):
                raise TimeoutError(f"Timed out waiting for {key}")
            return self.data[key]


class FakeDist:
    def __init__(self, rank, world_size=2, initialized=True):
        self.rank = rank
        self.world_size = world_size
        self.initialized = initialized

    def is_initialized(self):
        return self.initialized

    def get_rank(self):
        return self.rank

    def get_world_size(self):
        return self.world_size

    def barrier(self):
        return None


class TCPStoreProbeTest(unittest.TestCase):
    def setUp(self):
        self.old_local_world = os.environ.get("LOCAL_WORLD_SIZE")
        os.environ["LOCAL_WORLD_SIZE"] = "1"

    def tearDown(self):
        if self.old_local_world is None:
            os.environ.pop("LOCAL_WORLD_SIZE", None)
        else:
            os.environ["LOCAL_WORLD_SIZE"] = self.old_local_world

    def run_pair(self, store, world_size=2, peer=1, sync=False):
        errors = []

        def run(rank):
            try:
                PROBE.tcpstore_ping_pong(
                    "unit_test",
                    store=store,
                    peer_rank=peer,
                    sync=sync,
                    dist_module=FakeDist(rank, world_size),
                )
            except Exception as exc:  # captured for assertion in the main thread
                errors.append((rank, exc))

        threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, peer)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=3)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        return errors

    def test_cross_rank_round_trip(self):
        store = FakeStore()
        self.assertEqual(self.run_pair(store), [])
        self.assertIn("__tcpstore_probe__/unit_test/request", store.data)
        self.assertEqual(
            store.data["__tcpstore_probe__/unit_test/request"],
            store.data["__tcpstore_probe__/unit_test/ack"],
        )

    def test_cross_node_default_peer(self):
        os.environ["LOCAL_WORLD_SIZE"] = "8"
        store = FakeStore()
        self.assertEqual(self.run_pair(store, world_size=16, peer=8), [])

    def test_barrier_mode(self):
        store = FakeStore()
        self.assertEqual(self.run_pair(store, sync=True), [])

    def test_stale_ack_is_rejected(self):
        store = FakeStore()
        store.set("__tcpstore_probe__/unit_test/ack", b"stale")
        errors = self.run_pair(store)
        self.assertTrue(errors)
        self.assertTrue(any("stale or mismatched" in str(exc) for _, exc in errors))

    def test_invalid_tag_is_rejected(self):
        with self.assertRaises(ValueError):
            PROBE.tcpstore_ping_pong(
                "bad/tag",
                store=FakeStore(),
                dist_module=FakeDist(0),
            )

    def test_invalid_peer_is_rejected(self):
        with self.assertRaises(ValueError):
            PROBE.tcpstore_ping_pong(
                "unit_test",
                store=FakeStore(),
                peer_rank=2,
                dist_module=FakeDist(0),
            )

    def test_uninitialized_process_group_is_rejected(self):
        with self.assertRaises(RuntimeError):
            PROBE.tcpstore_ping_pong(
                "unit_test",
                store=FakeStore(),
                dist_module=FakeDist(0, initialized=False),
            )


if __name__ == "__main__":
    unittest.main()
