"""Single-slot model manager and lease state machine."""

import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Model:
    id: str
    launcher: Path | None
    container_name: str
    api_id: str
    timeout: int


class Problem(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Manager:
    def __init__(self, models, backend, clock=time.monotonic):
        self.models = models
        self.backend = backend
        self.clock = clock
        self.lock = threading.Lock()
        self.leases = {}
        self.model = None
        self.container = None
        self.phase = 'idle'

    def _expire(self):
        now = self.clock()
        self.leases = {k: v for k, v in self.leases.items() if v['deadline'] > now}

    def _lookup(self, lease_id):
        self._expire()
        if lease_id not in self.leases:
            raise Problem(404, 'lease not found or expired')
        return self.leases[lease_id]

    def _view(self, lease):
        out = {k: v for k, v in lease.items() if k != 'deadline'}
        out['expires_in_seconds'] = max(0, round(lease['deadline'] - self.clock(), 3))
        return out

    def acquire(self, model_id, ttl):
        with self.lock:
            self._expire()
            model = self.models.get(model_id)
            if model is None:
                raise Problem(404, 'unknown model')
            if self.phase == 'ready' and not self.backend.serving(self.model, self.container):
                self.phase = 'failed'
                for lease in self.leases.values():
                    if lease['status'] == 'ready':
                        lease.update(status='failed', error='model API is no longer ready')
            live = any(l['status'] in ('starting', 'ready') for l in self.leases.values())
            same = model == self.model and self.phase in ('starting', 'ready')
            if not same and (live or self.phase == 'starting'):
                raise Problem(409, 'model slot is in use')
            if not same:
                self.backend.check(self.container)
                self.model, self.phase = model, 'starting'
            key = uuid.uuid4().hex
            lease = dict(id=key, model=model_id, status=self.phase, deadline=self.clock() + ttl)
            self.leases[key] = lease
            if not same:
                threading.Thread(target=self._switch, args=(model, self.container), daemon=True).start()
            return self._view(lease)

    def _switch(self, model, previous):
        container = previous
        error = None
        try:
            if previous is not None:
                self.backend.stop(previous)
                container = None
            self.backend.check(None)
            container = self.backend.start(model)
            self.backend.wait(model, container)
        except Exception as exc:
            error = str(exc)
        with self.lock:
            self.container = container
            self.phase = 'failed' if error is not None else 'ready'
            for lease in self.leases.values():
                if lease['model'] == model.id and lease['status'] == 'starting':
                    lease['status'] = self.phase
                    if error is not None:
                        lease['error'] = error

    def get(self, lease_id):
        with self.lock:
            return self._view(self._lookup(lease_id))

    def renew(self, lease_id, ttl):
        with self.lock:
            lease = self._lookup(lease_id)
            if lease['status'] == 'failed':
                raise Problem(409, 'cannot renew a failed lease')
            lease['deadline'] = self.clock() + ttl
            return self._view(lease)

    def release(self, lease_id):
        with self.lock:
            self._lookup(lease_id)
            del self.leases[lease_id]
