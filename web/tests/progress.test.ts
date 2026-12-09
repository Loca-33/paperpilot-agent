import test from 'node:test';
import assert from 'node:assert/strict';
import { progressEvent } from '../src/progress.ts';

test('parallel calls with the same tool name retain distinct status', () => {
  let steps = progressEvent([], { type: 'tool_start', seq: 1, data: { name: 'search_evidence', tool_call_id: 'a', title: '查找 A' } });
  steps = progressEvent(steps, { type: 'tool_start', seq: 2, data: { name: 'search_evidence', tool_call_id: 'b', title: '查找 B' } });
  steps = progressEvent(steps, { type: 'tool_failed', seq: 3, data: { name: 'search_evidence', tool_call_id: 'a', message: '参数不符' } });
  steps = progressEvent(steps, { type: 'tool_end', seq: 4, data: { name: 'search_evidence', tool_call_id: 'a', status: 'failed' } });
  steps = progressEvent(steps, { type: 'tool_end', seq: 5, data: { name: 'search_evidence', tool_call_id: 'b', status: 'no_match' } });
  assert.equal(steps.length, 2);
  assert.equal(steps[0].status, 'failed');
  assert.equal(steps[0].message, '参数不符');
  assert.equal(steps[1].status, 'no_match');
});

test('preparing is updated in place when execution starts', () => {
  let steps = progressEvent([], { type: 'tool_preparing', seq: 1, data: { name: 'read_paper_section', tool_call_id: 'a' } });
  steps = progressEvent(steps, { type: 'tool_start', seq: 2, data: { name: 'read_paper_section', tool_call_id: 'a', title: '补读章节' } });
  assert.equal(steps.length, 1);
  assert.equal(steps[0].status, 'running');
  assert.equal(steps[0].title, '补读章节');
});
