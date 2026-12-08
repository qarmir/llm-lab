import {createServer} from 'node:http';
import {createReadStream, statSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
import {proxy} from './proxy.mjs';

const dist = fileURLToPath(new URL('./dist/', import.meta.url));
if (!statSync(join(dist, 'index.html')).isFile()) throw new Error('Run npm run build first');
const types = {html: 'text/html; charset=utf-8', js: 'text/javascript; charset=utf-8', css: 'text/css; charset=utf-8'};
function port(key, fallback) {
  const value = Number(process.env[key] ?? fallback);
  if (!Number.isInteger(value) || value < 1 || value > 65535) throw new Error(`Invalid ${key}`);
  return value;
}
const uiPort = port('UI_PORT', 8080);
const managerPort = port('MANAGER_PORT', 8001);
const inferencePort = port('INFERENCE_PORT', 8000);
const server = createServer((req, res) => {
  if (proxy(req, res, managerPort, inferencePort)) return;
  const path = (req.url || '').split('?')[0];
  const asset = /^\/assets\/[a-zA-Z0-9_.-]+\.(js|css)$/.test(path);
  if (!['GET', 'HEAD'].includes(req.method) || (!asset && path !== '/')) {
    res.writeHead(404).end(); return;
  }
  const file = join(dist, asset ? path : 'index.html');
  const info = statSync(file, {throwIfNoEntry: false});
  if (!info?.isFile()) { res.writeHead(404).end(); return; }
  res.writeHead(200, {'Content-Type': types[file.split('.').at(-1)], 'Content-Length': info.size,
    'Cache-Control': asset ? 'public, max-age=31536000, immutable' : 'no-cache', 'X-Content-Type-Options': 'nosniff'});
  if (req.method === 'HEAD') res.end();
  else createReadStream(file).on('error', () => res.destroy()).pipe(res);
});
server.listen(uiPort, '0.0.0.0', () => console.log(`LLM Lab UI listening on 0.0.0.0:${uiPort}`));
