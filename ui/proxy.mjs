import {request} from 'node:http';

export function route(method, path, managerPort = 8001, inferencePort = 8000) {
  if (method === 'GET' && path === '/api/inference/models') return [inferencePort, '/v1/models'];
  if ((method === 'GET' && path === '/api/models') || (method === 'POST' && path === '/api/leases') ||
      (['GET', 'DELETE'].includes(method) && /^\/api\/leases\/[a-f0-9]{32}$/.test(path)) ||
      (method === 'POST' && /^\/api\/leases\/[a-f0-9]{32}\/renew$/.test(path))) return [managerPort, path.slice(4)];
  return null;
}

export function proxy(req, res, managerPort = 8001, inferencePort = 8000) {
  if (!req.url?.startsWith('/api/')) return false;
  const reply = (status, error) => {
    res.writeHead(status, {'Content-Type': 'application/json', 'Cache-Control': 'no-store'});
    res.end(JSON.stringify({error}));
  };
  if (req.method === 'GET' && req.url === '/api/settings') {
    res.writeHead(200, {'Content-Type': 'application/json', 'Cache-Control': 'no-store'});
    res.end(JSON.stringify({inference_port: inferencePort}));
    return true;
  }
  const target = route(req.method, req.url, managerPort, inferencePort);
  if (!target) { reply(404, 'Unknown API endpoint'); return true; }
  if (req.method !== 'GET' && (req.headers['sec-fetch-site'] === 'cross-site' ||
      (req.headers.origin && req.headers.origin !== `http://${req.headers.host}`))) {
    reply(403, 'Cross-origin control requests are not supported'); return true;
  }
  const length = Number(req.headers['content-length'] || 0);
  if (!Number.isSafeInteger(length) || length < 0 || length > 4096 || req.headers['transfer-encoding']) {
    reply(413, 'Request body is too large or has no fixed size'); return true;
  }
  const [port, path] = target;
  const upstream = request({hostname: '127.0.0.1', port, path, method: req.method,
    headers: {'Content-Type': 'application/json', 'Content-Length': length}}, (r) => {
    res.writeHead(r.statusCode ?? 502, {'Content-Type': 'application/json', 'Cache-Control': 'no-store'});
    r.on('error', () => res.destroy());
    r.pipe(res);
  });
  upstream.setTimeout(22000, () => upstream.destroy());
  upstream.on('error', () => {
    if (!res.headersSent) reply(502, port === inferencePort ? 'Inference API is not ready' : 'Model manager is unavailable');
    else res.destroy();
  });
  res.on('close', () => upstream.destroy());
  req.pipe(upstream);
  return true;
}
