import os
import subprocess
import tempfile
import unittest
from pathlib import Path


LAUNCHER = Path(__file__).resolve().parents[1] / 'launchers/docker/inkling-2-mini.sh'


class InklingLauncherTests(unittest.TestCase):
    def test_help_documents_prepare_without_accessing_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, MODEL_DIR=f'{directory}/weights', REPO_DIR=f'{directory}/overlay')
            result = subprocess.run(['bash', str(LAUNCHER), '--help'], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--prepare', result.stdout)
            self.assertEqual(list(Path(directory).iterdir()), [])
