import assert from 'node:assert/strict';
import test from 'node:test';
import { createTextPlayback } from '../src/textPlayback.ts';

function display() {
  const frames: string[] = [];
  let nextFrame: (() => void) | undefined;
  const playback = createTextPlayback(text => frames.push(text), (callback, delay) => {
    assert.equal(delay, 40);
    assert.equal(nextFrame, undefined, 'A burst must not schedule simultaneous updates');
    nextFrame = callback;
    return () => { nextFrame = undefined; };
  });
  function tick() {
    const callback = nextFrame;
    assert.ok(callback);
    nextFrame = undefined;
    callback();
  }
  return { playback, frames, tick, hasPendingFrame: () => Boolean(nextFrame) };
}

test('a long report stays paced even when its verified text and completion arrive in a burst', () => {
  const { playback, frames, tick, hasPendingFrame } = display();
  const first = '论文分析：研究方法与依据。'.repeat(220);
  const second = '复现计划：数据、步骤与验收。'.repeat(220);
  const content = first + second;
  let finalized = false;
  playback.append(first);
  playback.append(second);
  playback.replace(content);
  playback.finish(() => { finalized = true; });

  assert.deepEqual(frames, []);
  assert.equal(finalized, false);
  let length = 0;
  while (hasPendingFrame()) {
    tick();
    const frame = frames.at(-1)!;
    assert.ok(content.startsWith(frame));
    assert.ok(frame.length > length && frame.length - length <= 12);
    length = frame.length;
    if (length < content.length) assert.equal(finalized, false);
  }
  assert.equal(frames.at(-1), content);
  assert.ok(frames.length > 100);
  assert.equal(finalized, true);
});

test('display keeps joined characters together and replaces a rejected suffix without a jump', () => {
  const { playback, frames, tick, hasPendingFrame } = display();
  const emoji = '👩🏽‍🔬';
  playback.append('甲乙丙' + emoji + ' 尚待核验的正文');
  tick();
  assert.equal(frames.at(-1), '甲乙丙' + emoji);

  const verified = '甲乙丙经核验后只保留这一段结论';
  playback.replace(verified);
  assert.equal(frames.at(-1), '甲乙丙');
  while (hasPendingFrame()) tick();
  assert.equal(frames.at(-1), verified);
});

test('showing the full answer is explicit and a new answer cancels previous playback', () => {
  const { playback, frames, tick, hasPendingFrame } = display();
  playback.append('已生成的报告正文。'.repeat(25));
  playback.finish(() => assert.fail('Retracted text must never finalize'));
  playback.reset();
  assert.equal(hasPendingFrame(), false);

  const question = '新的回复会沿用逐字显示速度。';
  let finalized = false;
  playback.append(question);
  playback.finish(() => { finalized = true; });
  tick();
  assert.notEqual(frames.at(-1), question);
  playback.showAll();
  assert.equal(frames.at(-1), question);
  assert.equal(hasPendingFrame(), false);
  assert.equal(finalized, true);
});
