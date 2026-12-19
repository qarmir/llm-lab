import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from email.message import Message
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from model_manager import Manager, Model
from model_manager.__main__ import handler_for, load_models, ROOT
from test_model_manager import Backend


class HTTPTest(unittest.TestCase):
    @contextmanager
    def api(self, token=None):
        backend = Backend()
        backend.ready.set()
        manager = Manager({k: Model(k, None, k, f'api-{k}', 1) for k in ('a', 'b')}, backend)
        with patch.dict(os.environ):
            if token is None:
                os.environ.pop('LLM_MANAGER_EXPERIMENT_TOKEN', None)
            else:
                os.environ['LLM_MANAGER_EXPERIMENT_TOKEN'] = token
            handler = handler_for(manager, 8000)
        with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
            thread.start()
            try:
                def call(method, path, data=None, authorization=None):
                    headers = {} if authorization is None else {'Authorization': authorization}
                    conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
                    try:
                        conn.request(method, path, json.dumps(data) if data is not None else None, headers)
                        response = conn.getresponse()
                        raw = response.read()
                        if path.startswith('/experiments'):
                            self.assertEqual(response.getheader('Cache-Control'), 'no-store')
                            if response.status == 401:
                                self.assertEqual(response.getheader('WWW-Authenticate'), 'Bearer')
                        return response.status, json.loads(raw) if raw else None
                    finally:
                        conn.close()
                yield call, backend
            finally:
                server.shutdown()
                thread.join()

    def test_lease_api(self):
        with self.api() as (call, _):
            self.assertEqual(call('GET', '/models')[0], 200)
            self.assertEqual(call('POST', '/leases', {'model': 'not-registered'})[0], 404)
            self.assertEqual(call('POST', '/leases', {'model': 'a', 'ttl_seconds': True})[0], 400)
            status, lease = call('POST', '/leases', {'model': 'a'})
            self.assertEqual(status, 202)
            assert isinstance(lease, dict)
            self.assertEqual(lease['api_model_id'], 'api-a')
            self.assertEqual(lease['inference_port'], 8000)
            path = f"/leases/{lease['id']}"
            self.assertEqual(call('GET', path)[0], 200)
            self.assertEqual(call('POST', '/leases', {'model': 'b'})[0], 409)
            self.assertEqual(call('POST', path + '/renew', {'ttl_seconds': 10})[0], 200)
            self.assertEqual(call('DELETE', path), (204, None))
            self.assertEqual(call('GET', path)[0], 404)

    def test_experiment_api_disabled_with_unset_or_empty_token(self):
        for token in (None, ''):
            with self.subTest(token=token), self.api(token) as (call, backend):
                self.assertEqual(call('POST', '/experiments', {'lease_id': 'bad'}, 'Bearer test-token')[0], 404)
                finish = f"/experiments/{'0' * 32}/finish"
                self.assertEqual(call('POST', finish, authorization='Bearer test-token'),
                                 (404, {'error': 'unknown endpoint'}))
                self.assertEqual(backend.log_reads, [])

    def test_experiment_api_requires_bearer_for_create_and_finish_after_release(self):
        with self.api('test-token') as (call, backend):
            _, lease = call('POST', '/leases', {'model': 'a'})
            assert isinstance(lease, dict)
            path = f"/leases/{lease['id']}"
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                _, state = call('GET', path)
                if state and state['status'] == 'ready':
                    break
                time.sleep(.01)
            else:
                self.fail('lease did not become ready')
            data = {'lease_id': lease['id']}
            invalid = (None, 'Bearer wrong', 'Basic test-token', 'Bearer octet-\xff')
            for header in invalid:
                self.assertEqual(call('POST', '/experiments', data, header)[0], 401)
            bearer = 'Bearer test-token'
            self.assertEqual(call('POST', '/experiments', {'lease_id': 'bad'}, bearer)[0], 400)
            status, experiment = call('POST', '/experiments', data, bearer)
            self.assertEqual(status, 201)
            assert isinstance(experiment, dict)
            self.assertEqual(experiment['model'], 'a')
            self.assertIn('started_at', experiment)
            finish = f"/experiments/{experiment['id']}/finish"
            self.assertEqual(call('DELETE', path), (204, None))
            for header in invalid:
                self.assertEqual(call('POST', finish, authorization=header)[0], 401)
            self.assertEqual(backend.log_reads, [])
            status, result = call('POST', finish, authorization=bearer)
            self.assertEqual(status, 200)
            assert isinstance(result, dict)
            self.assertEqual(result['logs'], 'benchmark\n')
            self.assertFalse(result['truncated'])
            self.assertIn('ended_at', result)
            self.assertEqual(call('POST', finish, authorization=bearer), (200, result))

    def test_finish_permits_cover_encoding_and_socket_writes(self):
        backend = Backend()
        backend.current = 'a'
        now = 100
        manager = Manager({'a': Model('a', None, 'a', 'api-a', 1)}, backend,
                          wall_clock=lambda: now)
        manager.model, manager.container, manager.phase = manager.models['a'], 'a', 'ready'
        lease_id = manager.acquire('a', 60)['id']
        first = manager.start_experiment(lease_id)['id']
        now += 1
        manager.finish_experiment(first)
        second = manager.start_experiment(lease_id)['id']
        now += 1
        manager.finish_experiment(second)
        third = manager.start_experiment(lease_id)['id']
        now += 1
        backend.log_reads.clear()

        with patch.dict(os.environ, {'LLM_MANAGER_EXPERIMENT_TOKEN': 'test-token'}):
            handler_type = handler_for(manager, 8000)

        def handler(key, authorized=True, write=None):
            request = handler_type.__new__(handler_type)
            request.path = f'/experiments/{key}/finish'
            request.command = 'POST'
            request.headers = Message()
            if authorized:
                request.headers['Authorization'] = 'Bearer test-token'
            request.send_response = Mock()
            request.send_header = Mock()
            request.end_headers = Mock()
            request.wfile = Mock(write=Mock(side_effect=write))
            return request

        def expect_status(request, status):
            request.dispatch()
            request.send_response.assert_called_once_with(status)

        def second_write(_):
            expect_status(handler(third, authorized=False), 401)
            expect_status(handler(third), 429)
            self.assertEqual(len(backend.log_reads), 2)
            raise TimeoutError('test socket send timed out')

        second_request = handler(second, write=second_write)
        first_request = handler(first, write=lambda _: expect_status(second_request, 200))
        encode = json.dumps

        def check_encode(payload):
            if payload.get('id') == second:
                expect_status(handler(third), 429)
            return encode(payload)

        with patch('model_manager.__main__.json.dumps', side_effect=check_encode):
            expect_status(first_request, 200)
        self.assertTrue(second_request.close_connection)

        # Both permits must return, including the one whose socket timed out.
        fixed_end = now
        now += 10
        other = handler(first)
        retry = handler(third, write=lambda _: expect_status(other, 200))
        expect_status(retry, 200)
        self.assertEqual(backend.log_reads[-2], ('a', fixed_end - 1, fixed_end))

    def test_registry_points_to_supported_docker_launchers(self):
        models = load_models(ROOT / 'config/models.toml')
        self.assertEqual({key: model.api_id for key, model in models.items()}, {
            'deepseek-v4.1-flash': 'deepseek-v4.1-flash',
            'deepseek-v4.1-flash-1214': 'deepseek-v4.1-flash-1214',
            'deepseek-v4.1-flash-1214-ud-iq1-m': 'deepseek-v4.1-flash-1214-ud-iq1-m',
            'deepseek-v4.1-flash-1214-ud-q2-k-xl': 'deepseek-v4.1-flash-1214-ud-q2-k-xl',
            'Qwen/Qwen3.8-27B-FP8': 'Qwen/Qwen3.8-27B-FP8',
            'inkling-2-mini-w4a16': 'inkling-2-mini-w4a16',
            'Qwen4-35B-A3B-GSQ-RCO-IQ3_S': 'Qwen4-35B-A3B-GSQ-RCO-IQ3_S',
            'Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S': 'Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S',
            'Swift-Qwen4-35B-A3B-Q4_K_M': 'Swift-Qwen4-35B-A3B-Q4_K_M',
            'Swift-Qwen4-35B-A3B-Q4_K_XL': 'Swift-Qwen4-35B-A3B-Q4_K_XL',
            'Swift-Qwen4-35B-A3B-Q5_K_XL': 'Swift-Qwen4-35B-A3B-Q5_K_XL',
            'Qwen/Qwen3-8B': 'Qwen/Qwen3-8B',
            'kimi-k3.1-pro-iq1-s': 'kimi-k3.1-pro-iq1-s',
            'Muse-Glimmer-1.5-30B-UD-Q4_K_XL': 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL',
        })

    def test_registry_key_must_match_api_id(self):
        source = (ROOT / 'config/models.toml').read_text()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'models.toml'
            path.write_text(source.replace('[models."inkling-2-mini-w4a16"]',
                                           '[models."inkling-old-name"]', 1))
            with self.assertRaises(ValueError) as ctx:
                load_models(path)
            self.assertIn('registry key must match api_id', str(ctx.exception))
