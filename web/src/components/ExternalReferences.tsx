import { useEffect, useState } from 'react';
import { api } from '../api';
import type { ExternalPaper, Reference } from '../types';
import { Modal } from './Shared';

export function SaveReferenceButton({ paper }: { paper: ExternalPaper }) {
  const [state, setState] = useState('');
  return <span className="reference-action"><button className="text-link" disabled={state === 'saving' || state === 'saved'} onClick={() => { setState('saving'); void api('/references', { method: 'POST', body: JSON.stringify(paper) }).then(() => setState('saved')).catch(() => setState('failed')); }}>{state === 'saved' ? '已收藏元数据' : state === 'saving' ? '正在收藏…' : '收藏到个人空间'}</button>{state === 'failed' && <small role="alert">收藏失败，请重试</small>}</span>;
}

export function ExternalReferences({ close }: { close: () => void }) {
  const [records, setRecords] = useState<Reference[]>([]); const [error, setError] = useState('');
  const load = () => api<Reference[]>('/references').then(setRecords).catch(e => setError(e.message));
  useEffect(() => { void load(); }, []);
  return <Modal title="已收藏的外部论文" close={close}><p className="muted">仅保存论文元数据与来源链接，未下载或读取全文。PDF 上传后才会进入可检索的个人论文库。</p>{error && <p role="alert">{error}</p>}<div className="discovery-results">{records.map(p => <article key={p.id}><a href={p.url || p.doi} target="_blank" rel="noopener noreferrer">{p.title}</a><small>{p.provider} · {p.year || '年份未知'} · 未读全文</small><button className="text-link" onClick={() => { void api(`/references/${p.id}`, { method: 'DELETE' }).then(load).catch(e => setError(e.message)); }}>移除收藏</button></article>)}{!records.length && <p>暂无收藏。可在“发现论文”或对话的外部检索结果中收藏。</p>}</div></Modal>;
}
