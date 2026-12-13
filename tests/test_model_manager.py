import threading
import time
import unittest
from unittest.mock import patch

from model_manager import MAX_EXPERIMENTS, Manager, Model, Problem


class Backend:
    def __init__(self):
        self.current = None
        self.foreign = False
        self.ready = threading.Event()
        self.starts = []
        self.stops = []
        self.log_reads = []

    def check(self, current):
        if self.foreign:
            raise Problem(409, 'foreign listener')

    def start(self, model):
        self.starts.append(model.id)
        self.current = model.id
        return model.id

    def wait(self, model, container):
        if not self.ready.wait(1):
            raise RuntimeError('not ready')

    def serving(self, model, container):
        return self.current == container

    def stop(self, container):
        self.stops.append(container)
        self.current = None

    def logs(self, container, start_ns, end_ns):
        self.log_reads.append((container, start_ns, end_ns))
        return {'logs': 'benchmark\n', 'truncated': False}


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.backend = Backend()
        self.now = 1000
        self.wall = 1_800_000_000_000_000_123
        self.manager = Manager({k: Model(k, None, k, k, 1) for k in ('a', 'b')},
                               self.backend, clock=lambda: self.now, wall_clock=lambda: self.wall)

    def await_state(self, lease, expected):
        deadline = time.monotonic() + 2
        state = lease
        while time.monotonic() < deadline:
            state = self.manager.get(lease['id'])
            if state['status'] == expected:
                return state
            time.sleep(.01)
        self.fail(state)

    def test_start_protect_and_switch_slot(self):
        a = self.manager.acquire('a', 60)
        self.assertEqual(a['status'], 'starting')
        b = self.manager.acquire('a', 60)
        with self.assertRaises(Problem) as err:
            self.manager.acquire('b', 60)
        self.assertEqual(err.exception.status, 409)
        self.backend.ready.set()
        self.await_state(a, 'ready')
        self.await_state(b, 'ready')
        self.manager.release(a['id'])
        self.assertFalse(self.backend.stops)
        self.manager.release(b['id'])
        self.assertFalse(self.backend.stops)
        c = self.manager.acquire('b', 60)
        self.await_state(c, 'ready')
        self.assertEqual(self.backend.starts, ['a', 'b'])
        self.assertEqual(self.backend.stops, ['a'])

    def test_expiration_and_renewal(self):
        self.backend.ready.set()
        a = self.manager.acquire('a', 30)
        self.await_state(a, 'ready')
        self.now += 20
        self.manager.renew(a['id'], 60)
        self.now += 20
        self.assertEqual(self.manager.get(a['id'])['status'], 'ready')
        self.now += 61
        with self.assertRaises(Problem) as err:
            self.manager.get(a['id'])
        self.assertEqual(err.exception.status, 404)
        self.await_state(self.manager.acquire('b', 30), 'ready')

    def test_foreign_listener_is_never_stopped(self):
        self.backend.foreign = True
        with self.assertRaises(Problem) as err:
            self.manager.acquire('a', 30)
        self.assertEqual(err.exception.status, 409)
        self.assertEqual(self.backend.stops, [])
        self.assertEqual(self.backend.starts, [])

    def test_failed_start_is_visible_and_retryable(self):
        a = self.manager.acquire('a', 30)
        failed = self.await_state(a, 'failed')
        self.assertEqual(failed['error'], 'not ready')
        self.backend.ready.set()
        self.await_state(self.manager.acquire('b', 30), 'ready')
        self.assertEqual(self.backend.stops, ['a'])

    def test_experiment_uses_original_container_and_freezes_window_on_finish(self):
        self.backend.ready.set()
        lease = self.await_state(self.manager.acquire('a', 30), 'ready')
        start = self.wall
        experiment = self.manager.start_experiment(lease['id'])
        self.manager.release(lease['id'])
        self.await_state(self.manager.acquire('b', 30), 'ready')
        self.wall += 42
        first = self.manager.finish_experiment(experiment['id'])
        self.wall += 42
        self.assertEqual(self.manager.finish_experiment(experiment['id']), first)
        self.assertEqual(first['logs'], 'benchmark\n')
        self.assertEqual(first['model'], 'a')
        self.assertEqual(self.backend.log_reads, [('a', start, start + 42)] * 2)

    def test_experiment_rejects_unready_lease_and_expires_metadata(self):
        lease = self.manager.acquire('a', 30)
        with self.assertRaises(Problem) as err:
            self.manager.start_experiment(lease['id'])
        self.assertEqual(err.exception.status, 409)
        self.backend.ready.set()
        self.await_state(lease, 'ready')
        experiment = self.manager.start_experiment(lease['id'])
        self.now += 86400
        with self.assertRaises(Problem) as err:
            self.manager.finish_experiment(experiment['id'])
        self.assertEqual(err.exception.status, 404)

    def test_experiment_failed_log_read_preserves_finish_window(self):
        self.backend.ready.set()
        lease = self.await_state(self.manager.acquire('a', 30), 'ready')
        experiment_id = self.manager.start_experiment(lease['id'])['id']
        start = self.wall
        self.wall += 42
        finish_at = self.wall
        with patch.object(self.backend, 'logs', side_effect=Problem(503, 'Docker logs timed out')):
            with self.assertRaises(Problem) as err:
                self.manager.finish_experiment(experiment_id)
            self.assertEqual(err.exception.status, 503)
        self.wall += 42
        self.manager.finish_experiment(experiment_id)
        self.assertEqual(self.backend.log_reads, [('a', start, finish_at)])

    def test_only_one_live_unfinished_capture_can_pin_the_slot(self):
        self.backend.ready.set()
        first = self.await_state(self.manager.acquire('a', 30), 'ready')['id']
        second = self.manager.acquire('a', 60)['id']
        first_id = self.manager.start_experiment(first)['id']
        for lease_id in (first, second):
            with self.assertRaises(Problem) as err:
                self.manager.start_experiment(lease_id)
            self.assertEqual(err.exception.status, 409)
        self.now += 30
        self.manager.start_experiment(second)
        # The expired lease no longer pins the slot, but its capture can finish.
        self.wall += 42
        self.manager.finish_experiment(first_id)

    def test_full_history_recycles_oldest_abandoned_after_lease_churn(self):
        self.backend.ready.set()
        self.await_state(self.manager.acquire('a', 30), 'ready')
        records = []
        for _ in range(MAX_EXPERIMENTS):
            lease_id = self.manager.acquire('a', 30)['id']
            records.append(self.manager.start_experiment(lease_id)['id'])
            self.manager.release(lease_id)
        lease_id = self.manager.acquire('a', 30)['id']
        self.manager.start_experiment(lease_id)
        self.assertEqual(len(self.manager.experiments), MAX_EXPERIMENTS)
        self.wall += 42
        with self.assertRaises(Problem) as err:
            self.manager.finish_experiment(records[0])
        self.assertEqual(err.exception.status, 404)
        self.manager.finish_experiment(records[1])

    def test_full_history_evicts_oldest_finished_before_older_abandoned(self):
        self.backend.ready.set()
        released = self.await_state(self.manager.acquire('a', 30), 'ready')['id']
        abandoned = self.manager.start_experiment(released)['id']
        self.manager.release(released)
        released = self.manager.acquire('a', 30)['id']
        oldest_finished = self.manager.start_experiment(released)['id']
        self.manager.release(released)
        live = self.manager.acquire('a', 30)['id']
        next_finished = self.manager.start_experiment(live)['id']
        self.wall += 42
        expected = self.manager.finish_experiment(next_finished)
        self.wall += 42
        self.manager.finish_experiment(oldest_finished)
        with patch('model_manager.MAX_EXPERIMENTS', 3):
            self.manager.start_experiment(live)
        with self.assertRaises(Problem) as err:
            self.manager.finish_experiment(oldest_finished)
        self.assertEqual(err.exception.status, 404)
        self.assertEqual(self.manager.finish_experiment(next_finished), expected)
        self.manager.finish_experiment(abandoned)
