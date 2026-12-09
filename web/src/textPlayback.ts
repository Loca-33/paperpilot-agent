// Network packets can arrive in bursts. The display consumes them at its own pace.
const FRAME_MS = 40;
const MIN_CHARACTERS = 4;
const MAX_CHARACTERS = 12;
const BACKLOG_STEP = 420;
const graphemes = new Intl.Segmenter(undefined, { granularity: 'grapheme' });

type Schedule = (callback: () => void, delay: number) => () => void;
const scheduleFrame: Schedule = (callback, delay) => {
  const timer = setTimeout(callback, delay);
  return () => clearTimeout(timer);
};

export function createTextPlayback(render: (text: string) => void, schedule = scheduleFrame) {
  let target = '';
  let visibleLength = 0;
  let cancelFrame: (() => void) | undefined;
  let afterPlayback: (() => void) | undefined;
  let showImmediately = false;

  function advance() {
    cancelFrame = undefined;
    const remaining = target.length - visibleLength;
    const characters = Math.min(MAX_CHARACTERS, MIN_CHARACTERS + Math.floor(remaining / BACKLOG_STEP));
    let count = 0;
    for (const { segment } of graphemes.segment(target.slice(visibleLength))) {
      visibleLength += segment.length;
      if (++count === characters) break;
    }
    render(target.slice(0, visibleLength));
    continuePlayback();
  }

  function continuePlayback() {
    if (showImmediately && visibleLength < target.length) {
      visibleLength = target.length;
      render(target);
    }
    if (visibleLength < target.length) {
      cancelFrame ??= schedule(advance, FRAME_MS);
      return;
    }
    cancelFrame?.();
    cancelFrame = undefined;
    const done = afterPlayback;
    afterPlayback = undefined;
    done?.();
  }

  return {
    reset() {
      cancelFrame?.();
      cancelFrame = undefined;
      afterPlayback = undefined;
      showImmediately = false;
      target = '';
      visibleLength = 0;
      render('');
    },
    append(text: string) {
      target += text;
      continuePlayback();
    },
    replace(text: string) {
      if (text === target) return;
      // Keep the prefix the user has seen, and pace any corrected suffix.
      const visible = target.slice(0, visibleLength);
      target = text;
      if (!text.startsWith(visible)) {
        let shared = 0;
        const limit = Math.min(visibleLength, text.length);
        while (shared < limit && visible[shared] === text[shared]) shared += 1;
        visibleLength = graphemes.segment(text).containing(shared)?.index ?? shared;
        render(target.slice(0, visibleLength));
      }
      continuePlayback();
    },
    finish(callback: () => void) {
      afterPlayback = callback;
      continuePlayback();
    },
    showAll() {
      showImmediately = true;
      continuePlayback();
    },
  };
}
