import { useEffect, useRef, type ReactNode } from 'react';
import { ChevronRight, FileText, X } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import type { Artifact, ExternalPaper } from '../types';

export const artifactNames: Record<string, string> = { analysis: '论文分析', plan: '实验与复现计划', experiments: '实验结果表', comparison: '论文专项比较' };

export const externalPaperCitation = (paper: ExternalPaper) => paper.citation_count == null ? '未提供引用次数' : `${paper.citation_source || paper.provider} 引用 ${paper.citation_count.toLocaleString()} 次`;

export function Markdown({ children, onSource }: { children: string; onSource?: (id: string) => void }) {
  const content = children.replace(/\[S(\d+)\]/g, (_, n) => `[${n}](#source-S${n})`);
  return <div className="markdown"><ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[[rehypeKatex, { trust: false, maxExpand: 1000, maxSize: 20 }]]} components={{
    img: ({ alt }) => <span className="muted">[图片：{alt || '未加载外部图片'}]</span>,
    a: ({ href, children: label }) => href?.startsWith('#source-')
      ? <button type="button" className="citation-link" onClick={() => onSource?.(href.slice(8))}>{label}</button>
      : <a href={href} target="_blank" rel="noopener noreferrer">{label}</a>,
  }}>{content}</ReactMarkdown></div>;
}

export function Modal({ title, children, close }: { title: string; children: ReactNode; close: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const closeRef = useRef(close); closeRef.current = close;
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    ref.current?.querySelector<HTMLElement>('input,button,select,textarea')?.focus();
    const keydown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') closeRef.current();
      if (event.key === 'Tab') {
        const items = Array.from(ref.current?.querySelectorAll<HTMLElement>('button,input,select,textarea,a[href]') || []).filter(x => !(x as HTMLButtonElement).disabled);
        const first = items[0], last = items[items.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
      }
    };
    document.addEventListener('keydown', keydown);
    return () => { document.removeEventListener('keydown', keydown); previous?.focus(); };
  }, []);
  return <div className="modal-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) closeRef.current(); }}><div className="modal" role="dialog" aria-modal="true" aria-label={title} ref={ref}><div className="modal-heading"><h2>{title}</h2><button type="button" className="icon-button" aria-label="关闭" onClick={close}><X size={19} /></button></div>{children}</div></div>;
}

export function ArtifactCard({ value, open }: { value: Artifact; open: (value: Artifact) => void }) {
  return <button className="artifact-card" onClick={() => open(value)}><span className="artifact-symbol"><FileText size={20} /></span><span><strong>{value.title}</strong><small>{artifactNames[value.kind] || '研究成果'} · 可预览和导出</small></span><ChevronRight size={17} /></button>;
}
