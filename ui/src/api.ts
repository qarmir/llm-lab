export type Model = {id: string; api_model_id: string; startup_timeout_seconds: number};
export type Lease = {id: string; model: string; status: 'starting' | 'ready' | 'failed'; expires_in_seconds: number; error?: string};
export type Live = {id: string; context_length?: number; max_model_len?: number; meta?: {n_ctx?: number}; status?: {value: string}};
export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}
export async function api<T>(path: string, method = 'GET', data?: object): Promise<T> {
  const r = await fetch(`/api${path}`, {method, cache: 'no-store', signal: AbortSignal.timeout(25000),
    headers: data ? {'Content-Type': 'application/json'} : undefined, body: data ? JSON.stringify(data) : undefined});
  if (r.status === 204) return undefined as T;
  const body = await r.json();
  if (!r.ok) throw new ApiError(r.status, body.error || `HTTP ${r.status}`);
  return body as T;
}
