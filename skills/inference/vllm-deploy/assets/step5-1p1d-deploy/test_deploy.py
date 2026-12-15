"""Offline checks for the 1P1D launch template. No NPU, process or network required."""

import json
import os
import unittest
from unittest.mock import patch

import launch


def example_config():
    config = launch.load()
    config.update(
        install_root="/example/runtime",
        runtime_env="/example/env.sh",
        python_bin="/example/python",
        model_path="/example/model",
        store_master_address="store.example:50088",
    )
    config["p_services"][0].update(ip="p.example", rpc_ip="p-rpc.example", comm_iface="p-net")
    config["d"].update(ips=["d.example"], rpc_ips=["d-rpc.example"], comm_iface="d-net")
    return config


@patch.dict(os.environ, {}, clear=True)
class DeploymentTests(unittest.TestCase):
    def test_missing_settings(self):
        for role in ("master", "p0", "d0", "proxy"):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "runtime_env"):
                launch.render(launch.load(), role)

    def test_master_and_proxy(self):
        config = example_config()
        _, _, master = launch.render(config, "master")
        self.assertEqual(master[0], "mooncake_master")
        self.assertEqual(master[master.index("--port") + 1], "50088")
        _, _, proxy = launch.render(config, "proxy")
        self.assertEqual(proxy[proxy.index("--prefiller-hosts") + 1], "p.example")
        self.assertEqual(proxy[proxy.index("--decoder-hosts") + 1], "d.example")

    def test_connector_pair_and_accuracy(self):
        config = example_config()
        for role, expected in (("p0", "kv_producer"), ("d0", "kv_consumer")):
            with self.subTest(role=role):
                script, _, argv = launch.render(config, role)
                self.assertEqual(script.count("\nexec "), 1)
                self.assertIn("--enforce-eager", argv)
                self.assertNotIn("--speculative-config", argv)
                additional = json.loads(argv[argv.index("--additional-config") + 1])
                self.assertIs(additional["enable_force_eplb"], False)
                kv = json.loads(argv[argv.index("--kv-transfer-config") + 1])
                self.assertEqual(kv["kv_role"], expected)
                p2p, store = kv["kv_connector_extra_config"]["connectors"]
                self.assertEqual(p2p["kv_connector"], "MooncakeConnectorV2")
                self.assertEqual(store["kv_connector"], "AscendStoreConnector")
                mc = store["kv_connector_extra_config"]["mooncake_config"]
                self.assertEqual(mc["master_server_address"], config["store_master_address"])

    def test_bad_topology(self):
        config = example_config()
        config["d"]["visible_devices"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "visible_devices"):
            launch.render(config, "d0")
        config = example_config()
        config["p_services"][0]["pp_partition"] = "1,1"
        with self.assertRaisesRegex(ValueError, "pp_partition"):
            launch.render(config, "p0")

    def test_reject_forced_routing_override(self):
        config = example_config()
        config["additional_config_extra"] = {"enable_force_eplb": True}
        with self.assertRaisesRegex(ValueError, "forced expert"):
            launch.render(config, "p0")
