import {useCallback, useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {api, ApiError, type Lease, type Live, type Model} from './api';
import './style.css';

const store = 'llm-lab-lease';
const ttl = 3600;
const number = new Intl.NumberFormat('en-US');
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);

function App() {
  const [models, setModels] = useState<Model[]>([]);
  const [live, setLive] = useState<Live | null>(null);
  const [inferencePort, setInferencePort] = useState<number | null>(null);
  const [online, setOnline] = useState<boolean>();
  const [lease, setLease] = useState<Lease | null>(null);
  const [leaseId, setLeaseId] = useState(() => sessionStorage.getItem(store));
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const epoch = useRef(0);
  const busyRef = useRef(false);

  const refresh = useCallback(async () => {
    const [registry, active, settings] = await Promise.allSettled([
      api<{models: Model[]}>('/models'), api<{data: Live[]}>('/inference/models'),
      api<{inference_port: number}>('/settings'),
    ]);
    setOnline(registry.status === 'fulfilled');
    if (registry.status === 'fulfilled') setModels(registry.value.models);
    setLive(active.status === 'fulfilled' ? (active.value.data[0] ?? null) : null);
    if (settings.status === 'fulfilled') setInferencePort(settings.value.inference_port);
  }, []);

  useEffect(() => {
    let done = false;
    let timer: ReturnType<typeof setTimeout>;
    async function tick() {
      await refresh();
      if (!done) timer = setTimeout(tick, 5000);
    }
    void tick();
    return () => { done = true; clearTimeout(timer); };
  }, [refresh]);

  useEffect(() => {
    if (!leaseId) return;
    let done = false;
    let timer: ReturnType<typeof setTimeout>;
    async function tick() {
      const revision = epoch.current;
      try {
        const result = await api<Lease>(`/leases/${leaseId}`);
        if (!done && !busyRef.current && epoch.current === revision) setLease(result);
      } catch (err) {
        if (!done && !busyRef.current && epoch.current === revision && err instanceof ApiError && err.status === 404) {
          sessionStorage.removeItem(store);
          setLeaseId(null);
          setLease(null);
          setNotice('The lease expired or the manager was restarted.');
        }
      }
      if (!done) timer = setTimeout(tick, 2500);
    }
    void tick();
    return () => { done = true; clearTimeout(timer); };
  }, [leaseId]);

  async function action(kind: 'acquire' | 'renew' | 'release', model?: string) {
    if (busyRef.current) return;
    busyRef.current = true;
    epoch.current++;
    setBusy(true);
    setNotice('');
    try {
      if (kind === 'release' && leaseId) {
        try { await api(`/leases/${leaseId}`, 'DELETE'); }
        catch (err) { if (!(err instanceof ApiError && err.status === 404)) throw err; }
        sessionStorage.removeItem(store);
        setLeaseId(null);
        setLease(null);
      } else if (kind === 'renew' && leaseId) {
        setLease(await api<Lease>(`/leases/${leaseId}/renew`, 'POST', {ttl_seconds: ttl}));
      } else if (kind === 'acquire' && model && !leaseId) {
        const result = await api<Lease>('/leases', 'POST', {model, ttl_seconds: ttl});
        sessionStorage.setItem(store, result.id);
        setLeaseId(result.id);
        setLease(result);
      }
    } catch (err) {
      setNotice(err instanceof ApiError && err.status === 409
        ? `The manager rejected the request: ${err.message}` : errorText(err));
    } finally {
      busyRef.current = false;
      setBusy(false);
      void refresh();
    }
  }

  const context = live?.context_length ?? live?.max_model_len ?? live?.meta?.n_ctx;
  return <main>
    <header><div><div className="eyebrow">LLM LAB / CONTROL</div><h1>Model Manager</h1></div>
      <div className="health" aria-live="polite"><i className={online ? 'up' : ''}/>{online === undefined ? 'Checking connection' : online ? 'Manager online' : 'Manager unavailable'}</div></header>
    <section className="slot" aria-labelledby="slot-heading"><div><h2 id="slot-heading">Inference slot</h2>
      <p className="model">{live?.id ?? (lease?.status === 'starting' ? 'Loading model' : 'No response from the inference API')}</p>
      <p className="muted">{context ? `${number.format(context)} context tokens` : 'Readiness is checked via /v1/models'}</p></div>
      {inferencePort && <code>{location.hostname}:{inferencePort}/v1</code>}</section>
    <section aria-labelledby="registry-heading"><h2 id="registry-heading">Model registry</h2>
      <ul className="registry">{models.map(model => {
        const loaded = live?.id === model.api_model_id && (!live?.status || live.status.value === 'loaded');
        return <li key={model.id}><div><div className="model">{model.id}</div><code>{model.api_model_id}</code></div>
          <div className="controls">{loaded && <span className="tag">Loaded</span>}
            <button disabled={busy || !online || Boolean(leaseId)} onClick={() => void action('acquire', model.id)}>{loaded ? 'Acquire lease' : 'Start model'}</button></div></li>;
      })}</ul>{!models.length && <p className="muted">{online ? 'No models are registered.' : 'Waiting for the model list.'}</p>}</section>
    <section className="lease" aria-labelledby="lease-heading"><h2 id="lease-heading">Lease for this tab</h2>
      {leaseId ? <><p aria-live="polite">{lease ? <><span className="model">{lease.model}</span> · {({starting:'Loading',ready:'Ready',failed:'Startup failed'})[lease.status]} · {Math.ceil(lease.expires_in_seconds / 60)} min remaining</> : 'Restoring lease…'}</p>
        {lease?.error && <pre className="error">{lease.error}</pre>}
        <div className="controls"><button disabled={busy || !online || lease?.status === 'failed'} onClick={() => void action('renew')}>Renew for one hour</button>
          <button className="secondary" disabled={busy || !online} onClick={() => void action('release')}>Release lease</button></div></> :
        <p className="muted">No active lease in this tab. Starting a model creates a one-hour lease.</p>}
      <p className="muted small">Releasing a lease does not unload the model or affect other clients’ leases.</p>
    </section>
    {notice && <p className="error" role="alert">{notice}</p>}
  </main>;
}

createRoot(document.getElementById('root')!).render(<App />);
