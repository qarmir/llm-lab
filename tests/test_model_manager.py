import threading
import time
import unittest

from model_manager import Manager, Model, Problem


class Backend:
    def __init__(self):
        self.current = None
        self.foreign = False
        self.ready = threading.Event()
        self.starts = []
        self.stops = []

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


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.backend = Backend()
        self.now = 1000
        self.manager = Manager({k: Model(k, None, k, k, 1) for k in ('a', 'b')},
                               self.backend, clock=lambda: self.now)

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
