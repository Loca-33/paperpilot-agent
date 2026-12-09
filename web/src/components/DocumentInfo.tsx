import { useEffect, useState } from 'react';
import type { DocumentProfile, IndexStatus, Paper } from '../types';
import { api } from '../api';

export function DocumentInfo({ paper, updated, notify }: { paper: Paper; updated: () => Promise<void>; notify: (s: string) => void }) {
  const [profile, setProfile] = useState<(DocumentProfile & { semantic_index: IndexStatus }) | null>(null);
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(paper.title);
  const [saving, setSaving] = useState(false);
  useEffect(() => { let active = true; void api<DocumentProfile & { semantic_index: IndexStatus }>(`/papers/${paper.id}/profile`).then(p => { if (active) setProfile(p); }).catch(e => notify(e.message)); return () => { active = false; }; }, [paper.id, paper.title, notify]);
  if (!profile) return null;
  return <div className="document-profile"><span className="tag">{profile.type_label}</span><span className="tag">{profile.semantic_index.available ? `语义索引 ${profile.semantic_index.indexed_chunks}/${profile.semantic_index.total_chunks}` : '关键词与章节检索'}</span>{profile.warnings.map(w => <p key={w}>{w}</p>)}{profile.title_conflict && <small>PDF 内嵌标题：{profile.metadata_title}<br />首页候选标题：{profile.body_title}</small>}{!paper.read_only && <button className="text-link" onClick={() => { setTitle(paper.title); setEditing(!editing); }}>修正展示标题</button>}{editing && <form className="title-editor" onSubmit={e => { e.preventDefault(); setSaving(true); void api(`/papers/${paper.id}`, { method: 'PATCH', body: JSON.stringify({ name: title.trim() }) }).then(async () => { await updated(); setEditing(false); notify('展示标题已更新，原 PDF 和历史记录保留。'); }).catch(e => notify(e.message)).finally(() => setSaving(false)); }}><input aria-label="论文展示标题" maxLength={100} required value={title} onChange={e => setTitle(e.target.value)} /><button className="button secondary" disabled={saving || !title.trim()}>保存</button></form>}<small>{profile.semantic_index.notice}</small></div>;
}
