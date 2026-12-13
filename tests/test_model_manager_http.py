import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer

from model_manager import Manager, Model
from model_manager.__main__ import handler_for, load_models, ROOT
from test_model_manager import Backend


class HTTPTest(unittest.TestCase):
    def test_lease_api(self):
        backend = Backend()
        backend.ready.set()
        manager = Manager({k: Model(k, None, k, f'api-{k}', 1) for k in ('a', 'b')}, backend)
        with ThreadingHTTPServer(('127.0.0.1', 0), handler_for(manager, 8000)) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                def call(method, path, data=None):
                    with_connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
                    try:
                        with_connection.request(method, path, json.dumps(data) if data is not None else None)
                        response = with_connection.getresponse()
                        raw = response.read()
                        return response.status, json.loads(raw) if raw else None
                    finally:
                        with_connection.close()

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
            finally:
                server.shutdown()
                thread.join()

    def test_registry_points_to_supported_docker_launchers(self):
        models = load_models(ROOT / 'config/models.toml')
        self.assertEqual({key: model.api_id for key, model in models.items()}, {
            'deepseek-v4.1-flash': 'deepseek-v4.1-flash',
            'qwen3.8-27b-fp8': 'Qwen/Qwen3.8-27B-FP8',
            'inkling-2-mini-w4a16': 'inkling-2-mini-w4a16',
            'qwen4-strata': 'Qwen4-35B-A3B-GSQ-RCO-IQ3_S',
            'swift-qwen4-strata': 'Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S',
            'swift-qwen4-strata-q4-k-m': 'Swift-Qwen4-35B-A3B-Q4_K_M',
            'swift-qwen4-strata-q4-k-xl': 'Swift-Qwen4-35B-A3B-Q4_K_XL',
            'qwen3-8b': 'Qwen/Qwen3-8B',
            'kimi-k3.1-pro-iq1-s': 'kimi-k3.1-pro-iq1-s',
        })
