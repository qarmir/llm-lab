import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'launchers/docker/muse-glimmer-1.5-30b-ud-q4-k-xl.sh'
WEIGHT = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
MMPROJ = 'mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'


class MuseGlimmerLauncherTests(unittest.TestCase):
    def config(self, **overrides):
        env = {key: value for key, value in os.environ.items()
               if key not in {'CTX', 'GPUS', 'PORT', 'BIND', 'NAME', 'DRAFT', 'USE_MMPROJ', 'LLM_MANAGER_OWNER'}}
        env.update({key: str(value) for key, value in overrides.items()})
        return json.loads(subprocess.check_output(['bash', str(LAUNCHER), '--print-config'], env=env, text=True))

    def test_default_config_pins_weights_and_engine(self):
        config = self.config()
        self.assertEqual(config['image'], 'llama-cpp-sm86:b4db4ebf88c5')
        command = config['command']
        self.assertIn('--init', command)
        self.assertIn('--pull=never', command)
        self.assertIn('"device=0,1"', command)
        self.assertEqual(command[command.index('-p') + 1], '0.0.0.0:8000:8000')
        server = command[command.index('/opt/llama.cpp/build/bin/llama-server'):]
        self.assertEqual(server[server.index('--model') + 1], f'/models/{WEIGHT}')
        self.assertEqual(server[server.index('--mmproj') + 1], f'/models/{MMPROJ}')
        self.assertEqual(server[server.index('--alias') + 1], 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL')
        self.assertEqual(server[server.index('--ctx-size') + 1], '600000')
        self.assertEqual(server[server.index('--n-gpu-layers') + 1], '999')
        # Sampling defaults follow the model card.
        self.assertEqual(server[server.index('--temp') + 1], '1.0')
        self.assertEqual(server[server.index('--top-p') + 1], '0.95')
        self.assertEqual(server[server.index('--top-k') + 1], '64')
        # Speculative decoding stays off until verified.
        self.assertNotIn('--spec-type', server)
        self.assertNotIn('--model-draft', server)

    def test_dflash2_draft_can_be_enabled(self):
        config = self.config(DRAFT='dflash2')
        server = config['command']
        server = server[server.index('/opt/llama.cpp/build/bin/llama-server'):]
        self.assertEqual(server[server.index('--model-draft') + 1],
                         '/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf')
        self.assertEqual(server[server.index('--spec-type') + 1], 'draft-dflash2')
        self.assertEqual(server[server.index('--spec-draft-n-max') + 1], '7')
        self.assertEqual(server[server.index('--flash-attn') + 1], 'on')

    def test_mmproj_can_be_disabled_for_text_only(self):
        config = self.config(USE_MMPROJ='off')
        server = config['command']
        server = server[server.index('/opt/llama.cpp/build/bin/llama-server'):]
        self.assertNotIn('--mmproj', server)
        self.assertNotIn(f'/models/{MMPROJ}', server)
        # The weights are still pinned.
        self.assertEqual(server[server.index('--model') + 1], f'/models/{WEIGHT}')

    def test_overrides_reach_the_launch_command(self):
        config = self.config(CTX=8192, GPUS='0', PORT=9000, BIND='127.0.0.1', NAME='muse-test')
        command = config['command']
        self.assertEqual(command[command.index('--ctx-size') + 1], '8192')
        self.assertEqual(command[command.index('--gpus') + 1], '"device=0"')
        self.assertEqual(command[command.index('-p') + 1], '127.0.0.1:9000:8000')
        self.assertEqual(command[command.index('--name') + 1], 'muse-test')

    def test_manager_owner_is_propagated_as_a_label(self):
        config = self.config(LLM_MANAGER_OWNER='owner-1')
        self.assertIn('llm.lab.manager.owner=owner-1', config['command'])

    def test_launch_requires_weights_before_docker_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_log = root / 'docker-run'
            shim = root / 'docker'
            shim.write_text('#!/bin/sh\n'
                            'case "$1 $2" in\n'
                            '  "image inspect") exit 0 ;;\n'
                            '  "run --detach") touch "$RUN_LOG" ;;\n'
                            '  *) exit 99 ;;\n'
                            'esac\n')
            shim.chmod(0o755)
            env = {**os.environ, 'ROOT': tmp, 'PATH': f'{tmp}:{os.environ["PATH"]}',
                   'RUN_LOG': str(run_log)}

            result = subprocess.run(['bash', str(LAUNCHER)], env=env, capture_output=True, text=True)
            self.assertFalse(run_log.exists(), 'missing weights reached docker run')
            self.assertEqual(result.returncode, 1)
            self.assertIn(f'Missing {root / WEIGHT}', result.stderr)

            for name in (WEIGHT, MMPROJ):
                (root / name).write_text('fixture')
            draft_env = {**env, 'DRAFT': 'dflash2'}
            result = subprocess.run(['bash', str(LAUNCHER)], env=draft_env, capture_output=True, text=True)
            self.assertFalse(run_log.exists(), 'missing drafter reached docker run')
            self.assertEqual(result.returncode, 1)
            self.assertIn(f'Missing {root / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"}', result.stderr)

            (root / 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf').write_text('fixture')
            result = subprocess.run(['bash', str(LAUNCHER)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(run_log.exists())


if __name__ == '__main__':
    unittest.main()