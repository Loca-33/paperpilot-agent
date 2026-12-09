import type { RunEvent } from './types';

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set('X-PaperPilot-Client', 'web');
  if (options.body && !(options.body instanceof FormData)) headers.set('Content-Type', 'application/json');
  const response = await fetch(`/api/v1${path}`, { ...options, headers, credentials: 'same-origin' });
  if (!response.ok) {
    let message = `请求未完成（${response.status}）`;
    try {
      const body = await response.json();
      if (typeof body.detail === 'string') message = body.detail;
      else if (Array.isArray(body.detail)) message = '输入内容不符合要求，请检查后重试。';
    } catch { /* Keep a readable fallback for network/proxy errors. */ }
    throw new ApiError(response.status, message);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export function subscribeRun(runId: string, onEvent: (event: RunEvent) => void, onDisconnect: (closed: boolean) => void) {
  const stream = new EventSource(`/api/v1/runs/${runId}/events`);
  let lastSequence = 0;
  const receive = (event: MessageEvent) => {
    const sequence = Number(event.lastEventId);
    if (sequence <= lastSequence) return;
    lastSequence = sequence;
    onEvent({ type: event.type, data: JSON.parse(event.data), seq: sequence });
    if (['complete', 'failed', 'cancelled', 'interrupted'].includes(event.type)) stream.close();
  };
  for (const name of ['status', 'task', 'tool_preparing', 'tool_start', 'tool_succeeded', 'tool_failed', 'tool_end', 'workflow', 'workflow_step', 'answer_start', 'answer_verified', 'run_outcome', 'token', 'artifact', 'complete', 'failed', 'cancelled', 'interrupted']) stream.addEventListener(name, receive as EventListener);
  stream.onerror = () => onDisconnect(stream.readyState === EventSource.CLOSED);
  return () => stream.close();
}

export function downloadMessage(content: string) {
  const url = URL.createObjectURL(new Blob([content], { type: 'text/markdown;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `PaperPilot_研究笔记_${new Date().toISOString().slice(0, 10)}.md`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
