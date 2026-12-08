import {test} from 'node:test';
import assert from 'node:assert/strict';
import {route} from './proxy.mjs';

test('routes only supported API methods and paths', () => {
  assert.deepEqual(route('GET','/api/models'),[8001,'/models']);
  assert.deepEqual(route('GET','/api/inference/models'),[8000,'/v1/models']);
  assert.deepEqual(route('GET','/api/inference/models',18001,18000),[18000,'/v1/models']);
  assert.deepEqual(route('GET','/api/models',18001,18000),[18001,'/models']);
  const id='a'.repeat(32);
  assert.deepEqual(route('POST',`/api/leases/${id}/renew`),[8001,`/leases/${id}/renew`]);
  assert.deepEqual(route('DELETE',`/api/leases/${id}`),[8001,`/leases/${id}`]);
  assert.equal(route('POST','/api/inference/models'),null);
  assert.equal(route('GET','/api/leases/../models'),null);
  assert.equal(route('GET','/api/unknown'),null);
});
