import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from model_manager.__main__ import load_models


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'launchers/docker/kimi-k3.1-pro-iq1-s.sh'


class KimiLauncherTests(unittest.TestCase):
    def run_launcher(self, directory, *args, **overrides):
        env = dict(os.environ, MODEL_DIR=str(Path(directory) / 'weights'), **overrides)
        return subprocess.run(['bash', str(LAUNCHER), *args], env=env, capture_output=True, text=True)

    def test_model_registry_exposes_launcher_with_matching_api_id(self):
        models = load_models(ROOT / 'config/models.toml')
        self.assertIn('kimi-k3.1-pro-iq1-s', models)
        model = models['kimi-k3.1-pro-iq1-s']
        self.assertEqual(model.launcher, LAUNCHER)
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_launcher(directory, '--print-config')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(model.api_id, json.loads(result.stdout)['api_id'])

    def test_print_config_does_not_need_prepared_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_launcher(directory, '--print-config', CTX='8192')
            self.assertEqual(result.returncode, 0, result.stderr)
            config = json.loads(result.stdout)
            self.assertEqual(config['api_id'], 'kimi-k3.1-pro-iq1-s')
            self.assertEqual(config['context'], 8192)
            self.assertEqual(config['shards'], 14)
            self.assertEqual(config['weights_bytes'], 592677343328)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_launch_refuses_missing_shards_without_calling_docker(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_launcher(directory, PATH='/usr/bin:/bin')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Run --prepare', result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_prepare_refuses_insufficient_space_before_downloading(self):
        with tempfile.TemporaryDirectory() as directory:
            for tool, command in [('df', 'printf "Available\\n0\\n"'), ('hf', 'touch "$CALL_LOG"')]:
                path = Path(directory) / tool
                path.write_text(f'#!/bin/sh\n{command}\n')
                path.chmod(0o755)
            log = Path(directory) / 'called-hf'
            result = self.run_launcher(directory, '--prepare', PATH=f'{directory}:/usr/bin:/bin', CALL_LOG=str(log))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Insufficient free space', result.stderr)
            self.assertFalse(log.exists())

    def test_launch_passes_offline_cpu_offload_and_manager_options(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            quant = root / 'weights/KLX-IQ1_S'
            quant.mkdir(parents=True)
            sizes = [44784790784, 44777866880, 43544741536] + [44315445024] * 9 + [44970175904, 15760763008]
            for part, size in enumerate(sizes, start=1):
                with (quant / f'Kimi-K3.1-Pro-KLX-IQ1_S-{part:05}-of-00014.gguf').open('wb') as shard:
                    shard.truncate(size)
            for tool, script in {
                'awk': '#!/bin/sh\nprintf "660000000 650000000\\n"\n',
                'docker': '#!/bin/sh\ncase "$1" in\nimage) exit 0 ;;\ninfo) echo "2 true" ;;\n'
                          'run) printf "%s\\n" "$@" > "$CALL_LOG" ;;\n*) exit 1 ;;\nesac\n',
            }.items():
                path = root / tool
                path.write_text(script)
                path.chmod(0o755)
            log = root / 'docker-args'
            result = self.run_launcher(directory, PATH=f'{directory}:/usr/bin:/bin', CALL_LOG=str(log),
                                       LLM_MANAGER_OWNER='managed', NAME='test-kimi', BIND='127.0.0.1',
                                       PORT='18000', CTX='4096')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(log.exists(), 'the launcher did not create a container')
            args = log.read_text().splitlines()
            for flag in ('--detach', '--init', '--cpu-moe'):
                self.assertIn(flag, args)
            for flag, value in {
                '--pull': 'never', '--name': 'test-kimi', '--label': 'llm.lab.manager.owner=managed',
                '--publish': '127.0.0.1:18000:8080', '--ctx-size': '4096',
                '--load-mode': 'none', '--lazy-mode': 'off', '--alias': 'kimi-k3.1-pro-iq1-s',
            }.items():
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertEqual(args[args.index('--memory-swap') + 1], args[args.index('--memory') + 1])
            self.assertTrue(args[args.index('--mount') + 1].endswith(',readonly'))
