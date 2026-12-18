import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'launchers/docker/swift-qwen4-strata.sh'
Q4_M_LAUNCHER = LAUNCHER.with_name('swift-qwen4-strata-q4-k-m.sh')
Q4_XL_LAUNCHER = LAUNCHER.with_name('swift-qwen4-strata-q4-k-xl.sh')


class SwiftQwen4StrataLauncherTests(unittest.TestCase):
    def config(self, draft=None, launcher=LAUNCHER):
        env = {key: value for key, value in os.environ.items()
               if key not in {'DRAFT', 'CTX', 'GPUS', 'KV', 'CHUNK', 'EFFORT', 'SWIFT_QUANT'}}
        if draft is not None:
            env['DRAFT'] = draft
        return json.loads(subprocess.check_output(['bash', str(launcher), '--print-config'], env=env, text=True))

    def test_default_uses_dflash2_and_swift_engram(self):
        config = self.config()
        args = config['args']
        self.assertEqual(config['model_name'], 'Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S')
        self.assertEqual(config['parallel'], 3)
        self.assertEqual(config['reasoning_effort'], 'xhigh')
        self.assertEqual(config['drafting'], 'dflash2')
        self.assertEqual(args[args.index('--draft') + 1], 'dflash2')
        self.assertEqual(args[args.index('--draft-fallback') + 1], 'none')
        self.assertEqual(args[args.index('--ple-gguf') + 1], '/models/engram/Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file')

    def test_drafting_can_be_disabled_for_a_control_run(self):
        config = self.config('off')
        self.assertEqual(config['drafting'], 'off')
        self.assertNotIn('--draft', config['args'])

    def test_q4_variants_have_separate_packs_and_keep_dflash2_and_context(self):
        baseline = self.config()['args']
        packs = {baseline[baseline.index('--pack') + 1]}
        for launcher, quant, parallel, p2p in ((Q4_M_LAUNCHER, 'Q4_K_M', 1, '1'),
                                               (Q4_XL_LAUNCHER, 'Q4_K_XL', 3, None)):
            with self.subTest(quant=quant):
                config = self.config(launcher=launcher)
                args = config['args']
                pack = args[args.index('--pack') + 1]
                self.assertEqual(config['model_name'], f'Swift-Qwen4-35B-A3B-{quant}')
                self.assertEqual(config['parallel'], parallel)
                self.assertEqual(config['env'].get('STRATA_P2P_HANDOFF'), p2p)
                self.assertEqual(args[args.index('--max-context') + 1], '655360')
                self.assertEqual(args[args.index('--draft') + 1], 'dflash2')
                self.assertNotIn(pack, packs)
                packs.add(pack)
                self.assertEqual(args[args.index('--ple-gguf') + 1], baseline[baseline.index('--ple-gguf') + 1])

    def test_launch_requires_native_experts_before_docker_run(self):
        config = self.config()
        args = config['args']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def host_path(flag):
                return root / Path(args[args.index(flag) + 1]).relative_to('/models')

            pack = host_path('--pack')
            tokenizer = root / Path(config['tokenizer']).relative_to('/models')
            for file in (host_path('--native'), pack / 'index.txt', pack / 'dense.bin',
                         tokenizer / 'vocab.json', host_path('--ple-gguf'),
                         host_path('--expert-profile'), host_path('--draft-model')):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text('fixture')
            (pack.parent / '.prepared').touch()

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
                   'DRAFT': 'dflash2', 'RUN_LOG': str(run_log),
                   'CTX': '655360', 'GPUS': '0,1', 'KV': 'int8', 'CHUNK': '4096', 'EFFORT': 'xhigh',
                   'SWIFT_QUANT': 'GSQ-RCO-IQ3_S'}

            def launch():
                return subprocess.run(['bash', str(LAUNCHER)], env=env, capture_output=True, text=True)

            native_experts = pack / 'native_experts.txt'
            result = launch()
            self.assertFalse(run_log.exists(), 'incomplete pack reached docker run')
            self.assertEqual(result.returncode, 1)
            self.assertIn(f'Missing {native_experts}', result.stderr)

            native_experts.write_text('fixture')
            result = launch()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(run_log.exists())
