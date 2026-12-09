import type { Message } from '../types';
import { stepNames } from '../progress';

const outcomeNames: Record<string, string> = { fulfilled: '已完成', partial: '部分完成', failed: '未完成', abstained: '证据不足，已拒答', needs_input: '需要补充资料', unknown: '历史任务，未评估完成度' };
const supportNames: Record<string, string> = { supported: '直接支持', partial: '部分支持', unsupported: '缺少支持', uncertain: '待核对' };
export function AnswerDiagnostics({ metadata: m }: { metadata: Message['metadata'] }) {
  return <div className="answer-diagnostics">{m.outcome && <p className={`outcome-badge outcome-${m.outcome}`}>{outcomeNames[m.outcome] || m.outcome}{m.unverified && ' · 未核验草稿'}<small>{m.outcome_notice}</small></p>}{Boolean(m.claims?.length) && <details><summary>结论支持覆盖 {m.supported_claims || 0}/{m.total_claims || m.claims?.length} · {Math.round((m.evidence_coverage || 0) * 100)}%</summary>{m.claims?.map(c => <div className="claim-review" key={c.claim_id}><strong>{c.claim_id} · {supportNames[c.claim_support_status] || c.claim_support_status}</strong><p>{c.text}</p><small>{c.source_ids.join('、') || '无原文引用'} · {c.claim_support_reason}</small></div>)}</details>}{Boolean(m.tool_trace?.length) && <details><summary>本轮工具记录（{m.tool_trace?.length}）</summary>{m.tool_trace?.map((t, i) => <p key={`${t.tool_call_id}-${i}`} className={`trace-${t.status}`}><strong>{t.tool}</strong> · {stepNames[t.status] || t.status}{t.cached && '（复用结果）'}{t.duration_ms !== undefined && ` · ${(t.duration_ms / 1000).toFixed(1)}s`}{t.error_code && <small>{t.error_code}</small>}</p>)}</details>}</div>;
}
