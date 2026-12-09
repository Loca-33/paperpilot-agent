import type { RunEvent } from './types';

export type ToolStep = { id: string; name: string; title: string; status: string; message?: string; duration_ms?: number };
export const stepNames: Record<string, string> = { preparing: '准备参数', running: '执行中', ok: '成功', completed: '完成', succeeded: '成功', no_match: '未找到匹配', partial: '部分完成', needs_review: '待核对', failed: '失败', cancelled: '已停止' };
export function progressEvent(old: ToolStep[], event: RunEvent): ToolStep[] {
  const d = event.data;
  if (event.type !== 'workflow_step' && !event.type.startsWith('tool_')) return old;
  const id = event.type === 'workflow_step' ? `${d.workflow_run_id}:${d.node}` : String(d.tool_call_id || d.name || 'protocol');
  const status = event.type === 'tool_failed' ? 'failed' : String(d.status || (event.type === 'tool_preparing' ? 'preparing' : event.type === 'tool_start' ? 'running' : 'ok'));
  const index = old.findIndex(s => s.id === id);
  const previous = index < 0 ? undefined : old[index];
  const item: ToolStep = { id, name: String(d.name || d.node || previous?.name || ''), title: String(d.title || previous?.title || d.name || '工具参数校验'), status, message: String(d.message || previous?.message || ''), duration_ms: typeof d.duration_ms === 'number' ? d.duration_ms : previous?.duration_ms };
  return index < 0 ? [...old, item] : old.map((s, i) => i === index ? item : s);
}
