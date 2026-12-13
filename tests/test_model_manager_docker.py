import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model_manager import Model, Problem
from model_manager.docker import Docker, OWNER_LABEL


class DockerStartTest(unittest.TestCase):
    def test_launcher_does_not_inherit_experiment_token(self):
        backend = Docker(8000)
        with tempfile.TemporaryDirectory() as temp:
            launcher = Path(temp) / 'launch.sh'
            launcher.write_text('test -z "${LLM_MANAGER_EXPERIMENT_TOKEN+x}"\n')
            model = Model('test', launcher, 'test', 'test', 1)
            info = {'Id': 'owned-id', 'State': {'Running': True},
                    'NetworkSettings': {'Ports': {'8000/tcp': [{'HostPort': '8000', 'HostIp': '0.0.0.0'}]}}}
            with (patch.dict(os.environ, LLM_MANAGER_EXPERIMENT_TOKEN='test-token'),
                  patch.object(backend, '_owned', return_value=info), patch.object(backend, 'stop')):
                self.assertEqual(backend.start(model), 'owned-id')


class DockerLogsTest(unittest.TestCase):
    def setUp(self):
        self.backend = Docker(8000)
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.cli = Path(temp) / 'docker'
        self.enterContext(patch.dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}'))
        self.enterContext(patch.object(self.backend, '_inspect', return_value={
            'Id': 'exact-id', 'Config': {'Labels': {OWNER_LABEL: self.backend.owner}},
            'State': {'Running': False},
        }))

    def script(self, body):
        self.cli.write_text('#!/bin/sh\n' + body)
        self.cli.chmod(0o755)

    def test_logs_select_exact_container_and_window_and_merge_streams(self):
        self.script('''[ "$*" = 'logs --timestamps --since 1800000000.000000123 --until 1800000000.000000345 exact-id' ] || exit 3
printf 'stdout\\n'
printf 'stderr\\n' >&2
''')
        result = self.backend.logs('exact-id', 1_800_000_000_000_000_123, 1_800_000_000_000_000_345)
        self.assertEqual(result, {'logs': 'stdout\nstderr\n', 'truncated': False})

    def test_logs_truncate_output_and_do_not_return_docker_errors_as_logs(self):
        self.script("printf '123456'\n")
        with patch('model_manager.docker.LOG_LIMIT', 4):
            self.assertEqual(self.backend.logs('exact-id', 1, 2), {'logs': '1234', 'truncated': True})
        self.script("printf 'daemon error' >&2\nexit 1\n")
        with self.assertRaises(Problem) as caught:
            self.backend.logs('exact-id', 1, 2)
        self.assertEqual(caught.exception.status, 503)
