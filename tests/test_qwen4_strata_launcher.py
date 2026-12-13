import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'launchers/docker/qwen4-strata.sh'


class Qwen4StrataLauncherTests(unittest.TestCase):
    def launch_config(self, draft=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docker = root / 'docker'
            docker.write_text('#!/bin/sh\nif [ "$1" = image ]; then exit 0; fi\nprintf "%s\\n" "$@"\n')
            docker.chmod(0o700)
            env = dict(os.environ, PATH=f'{root}:{os.environ["PATH"]}', ROOT=str(root), QUANT='IQ3_S')
            env.pop('DRAFT', None)
            if draft is not None:
                env['DRAFT'] = draft
            # The commit is part of the launcher/pack directory contract.
            commit = next(line.removeprefix('REF=') for line in LAUNCHER.read_text().splitlines()
                          if line.startswith('REF='))
            for file in (f'runtime/{commit}/IQ3_S/trunk.gguf', f'runtime/{commit}/IQ3_S/pack/index.txt',
                         f'runtime/{commit}/IQ3_S/pack/dense.bin', f'runtime/{commit}/IQ3_S/tokenizer/vocab.json',
                         'ngram/Qwen4-35B-A3B-ngram-BF16.gguf', 'expert-profile-40x256.bin', 'dflash2-q4_0-sel4.pack'):
                path = root / file
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('fixture')
            args = subprocess.check_output(['bash', str(LAUNCHER)], env=env, text=True).splitlines()
            return json.loads(next(arg.split('=', 1)[1] for arg in args if arg.startswith('STRATA_LAUNCH_CONFIG=')))

    def test_default_uses_dflash2_drafter(self):
        config = self.launch_config()
        self.assertEqual(config['drafting'], 'dflash2')
        args = config['args']
        self.assertEqual(args[args.index('--draft') + 1], 'dflash2')
        self.assertEqual(args[args.index('--draft-model') + 1], '/models/dflash2-q4_0-sel4.pack')

    def test_drafting_can_be_disabled(self):
        config = self.launch_config('off')
        self.assertEqual(config['drafting'], 'off')
        self.assertNotIn('--draft', config['args'])

    def test_prepare_upgrades_clean_checkout_to_new_pin(self):
        for pin_available_locally in (True, False):
            with self.subTest(pin_available_locally=pin_available_locally):
                self.check_prepare_pin(pin_available_locally=pin_available_locally)

    def test_prepare_refuses_dirty_checkout_before_fetch(self):
        self.check_prepare_pin(pin_available_locally=False, dirty=True)

    def check_prepare_pin(self, *, pin_available_locally, dirty=False):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            origin, repo, root = (temp / name for name in ('origin', 'vendor', 'models'))
            env = dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}', ROOT=str(root), REPO=str(repo),
                       DRAFT='off', QUANT='IQ3_S', CTX='655360', GIT_ALLOW_PROTOCOL='file')

            def git(cwd, *args):
                return subprocess.check_output(['git', '-C', str(cwd), *args], env=env, text=True).strip()

            def commit():
                git(origin, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                    '-c', 'commit.gpgsign=false', 'commit', '-qm', 'fixture revision')
                return git(origin, 'rev-parse', 'HEAD')

            git(temp, 'init', '-q', '-b', 'main', str(origin))
            (origin / 'source').write_text('old')
            git(origin, 'add', 'source')
            old = commit()
            git(temp, 'clone', '-q', str(origin), str(repo))
            git(repo, 'checkout', '-q', '--detach', old)
            (origin / 'source').write_text('new')
            git(origin, 'add', 'source')
            pin = commit()
            if pin_available_locally:
                git(repo, 'fetch', '-q', 'origin', 'main')
                git(repo, 'remote', 'set-url', 'origin', str(temp / 'missing-origin'))
            if dirty:
                (repo / 'source').write_text('local edit')

            launcher = temp / 'launchers/docker/qwen4-strata.sh'
            launcher.parent.mkdir(parents=True)
            launcher.write_text(''.join(f'REF={pin}\n' if line.startswith('REF=') else line
                                        for line in LAUNCHER.read_text().splitlines(keepends=True)))
            for name, command in (('docker', '[ "$1 $2" = "image inspect" ]'), ('hf', 'exit 0')):
                shim = temp / name
                shim.write_text(f'#!/bin/sh\n{command}\n')
                shim.chmod(0o700)
            runtime = root / 'runtime' / pin / 'IQ3_S'
            (runtime / 'tokenizer').mkdir(parents=True)
            (runtime / 'tokenizer/vocab.json').write_text('{}')
            (runtime / '.prepared').touch()

            result = subprocess.run(['bash', str(launcher), '--prepare'], env=env, capture_output=True, text=True)
            if dirty:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Expected a clean Strata checkout', result.stderr)
                self.assertEqual(git(repo, 'rev-parse', 'HEAD'), old)
                self.assertEqual(git(repo, 'rev-parse', 'origin/main'), old)
                self.assertEqual((repo / 'source').read_text(), 'local edit')
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(git(repo, 'rev-parse', 'HEAD'), pin)
                self.assertEqual(git(repo, 'rev-parse', '--abbrev-ref', 'HEAD'), 'HEAD')
                self.assertEqual(git(repo, 'status', '--porcelain'), '')
