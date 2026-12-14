"""Run the model manager with Python 3.11+ and Docker CLI access."""

import argparse
import hmac
import json
import logging
import os
import re
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import EXPERIMENT_TOKEN_ENV, Manager, Model, Problem
from .docker import Docker

ROOT = Path(__file__).resolve().parent.parent
LEASE_PATH = re.compile(r'/leases/([a-f0-9]{32})(/renew)?')
EXPERIMENT_FINISH_PATH = re.compile(r'/experiments/([a-f0-9]{32})/finish')
MAX_CONCURRENT_FINISH_RESPONSES = 2
LOG = logging.getLogger('model_manager')


def load_models(path):
    with path.open('rb') as stream:
        rows = tomllib.load(stream)['models']
    models = {}
    docker_launchers = (ROOT / 'launchers/docker').resolve()
    for model_id, row in rows.items():
        launcher = (ROOT / row['launcher']).resolve(strict=True)
        if not launcher.is_relative_to(docker_launchers) or not launcher.is_file():
            raise ValueError(f'{model_id}: launcher must be in launchers/docker/')
        timeout = row['startup_timeout_seconds']
        if not isinstance(timeout, int) or not 1 <= timeout <= 7200:
            raise ValueError(f'{model_id}: invalid startup timeout')
        name = row['container_name']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,48}', name):
            raise ValueError(f'{model_id}: invalid Docker name prefix')
        if model_id != row['api_id']:
            raise ValueError(f'{model_id}: registry key must match api_id')
        models[model_id] = Model(model_id, launcher, name, row['api_id'], timeout)
    return models


def handler_for(manager, inference_port):
    experiment_token = os.environ.get(EXPERIMENT_TOKEN_ENV, '').encode('utf-8', errors='surrogateescape')
    finish_slots = threading.BoundedSemaphore(MAX_CONCURRENT_FINISH_RESPONSES)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def body(self):
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 <= size <= 4096:
                    raise Problem(413, 'request body too large')
                data = json.loads(self.rfile.read(size)) if size else {}
                if not isinstance(data, dict):
                    raise ValueError('expected an object')
                return data
            except (ValueError, UnicodeError) as exc:
                raise Problem(400, 'expected a JSON object') from exc

        def ttl(self, data):
            value = data.get('ttl_seconds', 3600)
            if type(value) is not int or not 1 <= value <= 86400:
                raise Problem(400, 'ttl_seconds must be an integer from 1 to 86400')
            return value

        def view(self, lease):
            return dict(lease, inference_port=inference_port,
                        api_model_id=manager.models[lease['model']].api_id)

        def authorize_experiment(self):
            if not experiment_token:
                raise Problem(404, 'unknown endpoint')
            headers = self.headers.get_all('Authorization', [])
            if len(headers) == 1:
                scheme, _, token = headers[0].partition(' ')
                if scheme.lower() == 'bearer' and hmac.compare_digest(token.encode('utf-8'), experiment_token):
                    return
            raise Problem(401, 'valid experiment bearer token required')

        def route(self, method, path):
            if (method, path) == ('GET', '/models'):
                return 200, {'models': [{'id': model.id, 'api_model_id': model.api_id,
                                         'startup_timeout_seconds': model.timeout}
                                        for model in manager.models.values()]}
            if (method, path) == ('POST', '/leases'):
                data = self.body()
                if not isinstance(data.get('model'), str):
                    raise Problem(400, 'model must be a string from GET /models')
                lease = manager.acquire(data['model'], self.ttl(data))
                return (202 if lease['status'] == 'starting' else 201), self.view(lease)
            if (method, path) == ('POST', '/experiments'):
                self.authorize_experiment()
                lease_id = self.body().get('lease_id')
                if not isinstance(lease_id, str) or not re.fullmatch(r'[a-f0-9]{32}', lease_id):
                    raise Problem(400, 'lease_id must be a lease identifier')
                return 201, manager.start_experiment(lease_id)
            match = LEASE_PATH.fullmatch(path)
            if match:
                lease_id, renew = match.groups()
                if method == 'POST' and renew:
                    return 200, self.view(manager.renew(lease_id, self.ttl(self.body())))
                if method == 'GET' and not renew:
                    return 200, self.view(manager.get(lease_id))
                if method == 'DELETE' and not renew:
                    manager.release(lease_id)
                    return 204, None
            raise Problem(404, 'unknown endpoint')

        def dispatch(self):
            path = ''
            finish = None
            acquired = False
            try:
                try:
                    path = urlsplit(self.path).path
                    finish = EXPERIMENT_FINISH_PATH.fullmatch(path)
                    if self.command == 'POST' and finish:
                        self.authorize_experiment()
                        acquired = finish_slots.acquire(blocking=False)
                        if not acquired:
                            # A busy response still fixes the window for a retry.
                            manager.freeze_experiment(finish[1])
                            raise Problem(429, 'too many concurrent experiment finish responses; retry later')
                        status, payload = 200, manager.finish_experiment(finish[1])
                    else:
                        status, payload = self.route(self.command, path)
                except Problem as exc:
                    status, payload = exc.status, {'error': str(exc)}
                except TimeoutError:
                    status, payload = 503, {'error': 'operation timed out'}
                except Exception:
                    LOG.exception('request failed')
                    status, payload = 500, {'error': 'internal error; see manager logs'}
                body = json.dumps(payload).encode() if payload is not None else b''
                self.send_response(status)
                if body:
                    self.send_header('Content-Type', 'application/json')
                if path == '/experiments' or finish:
                    self.send_header('Cache-Control', 'no-store')
                    if status == 401:
                        self.send_header('WWW-Authenticate', 'Bearer')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)
            except (TimeoutError, BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            finally:
                if acquired:
                    finish_slots.release()

        do_GET = do_POST = do_DELETE = dispatch

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--inference-port', type=int, default=8000)
    parser.add_argument('--registry', type=Path, default=ROOT / 'config/models.toml')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.inference_port <= 65535 or args.port == args.inference_port:
        parser.error('management and inference ports must be distinct and in 1..65535')
    if os.environ.get('DOCKER_HOST'):
        parser.error('use the host-local Docker daemon (unset DOCKER_HOST)')
    manager = Manager(load_models(args.registry), Docker(args.inference_port))
    with ThreadingHTTPServer((args.bind, args.port), handler_for(manager, args.inference_port)) as server:
        print(f'Model manager listening on {args.bind}:{args.port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
