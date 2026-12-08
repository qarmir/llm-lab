import {defineConfig} from 'vite';
import {proxy} from './proxy.mjs';
export default defineConfig({plugins: [{name: 'local-model-api', configureServer(server) {
  server.middlewares.use((req, res, next) => { if (!proxy(req, res)) next(); });
}}]});
