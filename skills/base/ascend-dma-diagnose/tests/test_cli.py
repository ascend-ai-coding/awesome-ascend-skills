"""Controller preflight and non-overwrite guarantees, without NPU imports."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from dmalib import cli,execution

class PreflightTests(unittest.TestCase):
    def setUp(self):
        # platform.platform() can spawn `file` on macOS; keep subprocess
        # fixtures scoped to the explicit doctor probes on every test host.
        platform_probe=patch.object(cli.platform,'platform',return_value='fixture-controller')
        platform_probe.start()
        self.addCleanup(platform_probe.stop)

    @staticmethod
    def discovery(**overrides):
        value=dict(python='selected fixture Python',executable='/selected/python',python_supported=True,
                   frameworks={'torch':True,'torch_npu':True},env_scripts=['/selected/set_env.sh'])
        value.update(overrides)
        return subprocess.CompletedProcess([],0,'environment banner\nASCEND_DMA_DOCTOR_JSON:'+json.dumps(value)+'\n','')

    def test_doctor_checks_selected_container_interpreter_and_environment_for_both_probes(self):
        loaded=subprocess.CompletedProcess([],0,'{"scope":"imports only"}\n','')
        with patch.object(subprocess,'run',side_effect=[self.discovery(),loaded]) as probe, \
             patch.object(cli.importlib.util,'find_spec',return_value=None):
            data=cli.doctor(container='existing fixture',load_backend='torch',
                            env_script='/selected/env script.sh',python='/selected/python')
        self.assertEqual(data['scope'],'controller_host')
        self.assertFalse(data['frameworks']['torch'])
        self.assertTrue(data['execution_environment']['discovery']['frameworks']['torch'])
        self.assertEqual(data['execution_environment']['status'],'available')
        self.assertEqual(data['backend_load']['status'],'available')
        self.assertEqual(data['measurement_readiness'],'not_verified')
        for call in probe.call_args_list:
            argv=call.args[0]
            self.assertEqual(argv[:5],['docker','exec','existing fixture','bash','-lc'])
            words=shlex.split(argv[5])
            self.assertEqual(words[:5],['source','/selected/env script.sh','&&','exec','/selected/python'])
            self.assertNotIn('set_device(',words[-1])
            self.assertNotIn('aclInit(',words[-1])

    def test_doctor_preserves_missing_docker_and_timeout_in_saved_json(self):
        for error in (FileNotFoundError('docker executable missing'),subprocess.TimeoutExpired(['docker'],30)):
            with self.subTest(error=type(error).__name__),tempfile.TemporaryDirectory() as directory:
                output=Path(directory)/'doctor.json'
                with patch.object(subprocess,'run',side_effect=error) as probe, \
                     contextlib.redirect_stdout(io.StringIO()):
                    code=cli.main(['doctor','--container','existing','--load-backend','acl','--out',str(output)])
                data=json.loads(output.read_text())
                self.assertEqual(code,3)
                self.assertEqual(data['execution_environment']['status'],'unavailable')
                self.assertEqual(data['execution_environment']['failure_kind'],type(error).__name__)
                self.assertEqual(data['backend_load']['status'],'unavailable')
                self.assertIn('not attempted',data['backend_load']['error'])
                probe.assert_called_once()

    def test_doctor_backend_import_failure_is_nonzero_without_losing_error(self):
        missing=subprocess.CompletedProcess([],1,'','ModuleNotFoundError: torch_npu')
        with patch.object(subprocess,'run',side_effect=[self.discovery(),missing]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            code=cli.main(['doctor','--load-backend','torch'])
        data=json.loads(output.getvalue())
        self.assertEqual(code,3)
        self.assertEqual(data['execution_environment']['status'],'available')
        self.assertIn('ModuleNotFoundError',data['backend_load']['stderr'])

    def test_doctor_rejects_incomplete_metadata_and_old_python_before_loading_runtime(self):
        invalid=[subprocess.CompletedProcess([],0,'not a metadata record',''),
                 self.discovery(python_supported=False),
                 subprocess.CompletedProcess([],0,'ASCEND_DMA_DOCTOR_JSON:[]\n','')]
        for result in invalid:
            with self.subTest(stdout=result.stdout),patch.object(subprocess,'run',return_value=result) as probe:
                data=cli.doctor(load_backend='acl')
            self.assertEqual(data['execution_environment']['status'],'unavailable')
            self.assertEqual(data['backend_load']['status'],'unavailable')
            probe.assert_called_once()

    def test_doctor_discovery_without_backend_load_does_not_import_a_runtime(self):
        with patch.object(subprocess,'run',return_value=self.discovery()) as probe, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['doctor']),0)
        code=probe.call_args.args[0][-1]
        self.assertNotIn('import torch',code)
        self.assertNotIn('ctypes.CDLL',code)
        self.assertNotIn('backend_load',json.loads(output.getvalue()))

    def test_doctor_acl_load_uses_existing_library_without_initializing_it(self):
        loaded=subprocess.CompletedProcess([],0,'{"library":"fixture"}\n','')
        with patch.object(subprocess,'run',side_effect=[self.discovery(),loaded]) as probe:
            self.assertEqual(cli.doctor(load_backend='acl')['backend_load']['status'],'available')
        code=probe.call_args.args[0][-1]
        self.assertIn('ctypes.CDLL',code)
        self.assertIn('aclrtMemcpy',code)
        self.assertNotIn('aclInit(',code)
        self.assertNotIn('set_device(',code)

    def test_collect_refuses_nonempty_evidence_without_running_any_probe(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'raw-existing';p.write_text('preserve')
            with patch('dmalib.topology.collect') as collector, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(['collect','--out',d]),2)
                collector.assert_not_called()
            self.assertEqual(p.read_text(),'preserve')

    def test_pip_overlay_change_invalidates_environment_fingerprint(self):
        runner=execution.CaseRunner.__new__(execution.CaseRunner)
        runner.container=None;runner.env_script=None;runner.python=sys.executable;runner.performance='record';runner.pmu_enabled=False
        def probe(version):
            return subprocess.CompletedProcess([],0,'ASCEND_DMA_ENV_JSON:'+json.dumps(dict(python='fixture',packages={'torch':version,'torch-npu':'fixture'}))+'\n','')
        with patch.object(execution.subprocess,'run',return_value=probe('1.0')) as call:
            old=runner._environment_signature()
            self.assertNotIn('import torch',call.call_args.args[0][-1])
        with patch.object(execution.subprocess,'run',return_value=probe('2.0')):new=runner._environment_signature()
        self.assertNotEqual(old,new)

if __name__=='__main__':unittest.main()
