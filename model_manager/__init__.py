"""Single-slot model manager and lease state machine."""

import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

EXPERIMENT_TOKEN_ENV = 'LLM_MANAGER_EXPERIMENT_TOKEN'
EXPERIMENT_TTL = 86400
MAX_EXPERIMENTS = 256


def unix_timestamp(ns):
    seconds, nanoseconds = divmod(ns, 1_000_000_000)
    return f'{seconds}.{nanoseconds:09d}'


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
    def __init__(self, models, backend, clock=time.monotonic, wall_clock=time.time_ns):
        self.models = models
        self.backend = backend
        self.clock = clock
        self.wall_clock = wall_clock
        self.lock = threading.Lock()
        self.leases = {}
        self.experiments = {}
        self.model = None
        self.container = None
        self.phase = 'idle'

    def _expire(self):
        now = self.clock()
        self.leases = {k: v for k, v in self.leases.items() if v['deadline'] > now}
        self.experiments = {k: v for k, v in self.experiments.items() if v['deadline'] > now}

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

    def start_experiment(self, lease_id):
        with self.lock:
            lease = self._lookup(lease_id)
            model, container = self.model, self.container
            if (lease['status'] != 'ready' or self.phase != 'ready' or model is None
                    or model.id != lease['model'] or container is None):
                raise Problem(409, 'experiment requires a ready lease and a running container')
            oldest_finished = oldest_abandoned = None
            # Dict order is capture creation order, even if finishes arrive out of order.
            for key, item in self.experiments.items():
                if 'end' in item:
                    if oldest_finished is None:
                        oldest_finished = key
                else:
                    owner = self.leases.get(item['lease_id'])
                    if owner is not None and owner['status'] == 'ready':
                        raise Problem(409, 'an unfinished experiment already holds the capture slot')
                    if oldest_abandoned is None:
                        oldest_abandoned = key
            if not self.backend.serving(model, container):
                raise Problem(409, 'experiment requires a ready lease and a running container')
            key = uuid.uuid4().hex
            start = self.wall_clock()
            if len(self.experiments) >= MAX_EXPERIMENTS:
                evict = oldest_finished or oldest_abandoned
                assert evict is not None  # All existing records are recyclable after the check above.
                del self.experiments[evict]
            self.experiments[key] = dict(lease_id=lease_id, model=model.id, container=container, start=start,
                                         deadline=self.clock() + EXPERIMENT_TTL)
            return dict(id=key, model=model.id, container_id=container, started_at=unix_timestamp(start))

    def freeze_experiment(self, experiment_id):
        with self.lock:
            self._expire()
            item = self.experiments.get(experiment_id)
            if item is None:
                raise Problem(404, 'experiment not found, expired, or evicted')
            if 'end' not in item:
                end = self.wall_clock()
                if end <= item['start']:
                    raise Problem(503, 'system clock has not advanced past experiment start')
                item['end'] = end
            return item['container'], item['model'], item['start'], item['end']

    def finish_experiment(self, experiment_id):
        container, model, start, end = self.freeze_experiment(experiment_id)
        logs = self.backend.logs(container, start, end)
        return dict(id=experiment_id, model=model, container_id=container,
                    started_at=unix_timestamp(start), ended_at=unix_timestamp(end), **logs)
