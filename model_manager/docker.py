"""Docker adapter for explicitly registered launchers."""

import json
import os
import re
import socket
import subprocess
import time
import uuid
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from . import Problem

OWNER_LABEL = 'llm.lab.manager.owner'


class Docker:
    def __init__(self, port):
        self.port = port
        self.owner = uuid.uuid4().hex
        self.http = build_opener(ProxyHandler({}))

    def _docker(self, *args, timeout=15):
        return subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout)

    def _inspect(self, container):
        result = self._docker('container', 'inspect', container)
        if result.returncode:
            if 'No such' in result.stderr:
                return None
            raise Problem(503, result.stderr.strip() or 'Docker inspect failed')
        return json.loads(result.stdout)[0]

    def _owned(self, container):
        info = self._inspect(container)
        if info is not None and info['Config']['Labels'].get(OWNER_LABEL) != self.owner:
            raise Problem(409, 'container is not owned by this manager instance')
        return info

    def _publishes(self, info):
        ports = info['NetworkSettings']['Ports'] or {}
        return any(p['HostPort'] == str(self.port) and p['HostIp'] == '0.0.0.0'
                   for bindings in ports.values() for p in bindings or [])

    def check(self, current):
        if current:
            info = self._owned(current)
            if info and info['State']['Running'] and self._publishes(info):
                return
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(('0.0.0.0', self.port))
            except OSError as exc:
                raise Problem(409, f'inference port {self.port} is occupied; nothing was stopped') from exc

    def start(self, model):
        name = f'{model.container_name}-{uuid.uuid4().hex[:12]}'
        env = dict(os.environ, NAME=name, PORT=str(self.port), BIND='0.0.0.0', LLM_MANAGER_OWNER=self.owner)
        env.pop('MAYA_API_KEY', None)
        try:
            result = subprocess.run(['bash', str(model.launcher)], cwd=model.launcher.parent,
                                    env=env, capture_output=True, text=True, timeout=60)
            info = self._owned(name)
            if result.returncode or not info or not info['State']['Running'] or not self._publishes(info):
                detail = result.stderr.strip()[-1500:]
                if info and not info['State']['Running']:
                    detail = self._logs(name) or detail
                raise RuntimeError(f'{name}: launcher did not publish a running container: {detail}')
            return info['Id']
        except Exception:
            self.stop(name)
            raise

    def _logs(self, container):
        logs = self._docker('logs', '--tail', '20', container)
        return (logs.stdout + logs.stderr).strip()[-2000:]

    def _ready(self, model):
        try:
            with self.http.open(f'http://127.0.0.1:{self.port}/v1/models', timeout=2) as response:
                payload = json.load(response)
            return any(row.get('id') == model.api_id and
                       (row.get('status') or {}).get('value', 'loaded') == 'loaded'
                       for row in payload['data'])
        except (OSError, URLError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def serving(self, model, container):
        info = self._owned(container)
        # Do not invalidate active leases on a transient HTTP timeout under load.
        # Only a vanished or stopped container proves that the slot was lost.
        return bool(info and info['State']['Running'])

    def wait(self, model, container):
        deadline = time.monotonic() + model.timeout
        while time.monotonic() < deadline:
            info = self._owned(container)
            if not info or not info['State']['Running']:
                code = info['State']['ExitCode'] if info else 'missing'
                raise RuntimeError(f'{container[:12]}: container exited ({code}): {self._logs(container)}')
            if self._publishes(info) and self._ready(model):
                return
            time.sleep(2)
        raise RuntimeError(f'{container[:12]}: model {model.api_id} not ready after {model.timeout}s')

    def stop(self, container):
        info = self._owned(container)
        if info and info['State']['Running']:
            result = self._docker('stop', '--time', '30', info['Id'], timeout=45)
            if result.returncode:
                raise Problem(503, result.stderr.strip() or 'Docker stop failed')
