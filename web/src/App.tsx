import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent, type RefObject } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { ArrowDownToLine, ArrowUp, BookOpen, Check, ChevronDown, ChevronRight, FileText, KeyRound, Library, LoaderCircle, Menu, MessageSquare, MoreHorizontal, PanelLeftClose, Paperclip, Plus, Search, Settings2, ShieldCheck, Square, Trash2, X } from 'lucide-react';
import { Markdown, Modal, ArtifactCard, artifactNames, externalPaperCitation } from './components/Shared';
import { LibraryPage, PaperPage } from './components/KnowledgeLibrary';
import { api, downloadMessage, subscribeRun } from './api';
import type { Artifact, Collection, Conversation, ConversationDetail, Message, Paper, Run, RunEvent, Session, Source, SourceMode, ViewScope, TaskType } from './types';
import { progressEvent, stepNames, type ToolStep } from './progress';
import { SaveReferenceButton } from './components/ExternalReferences';
import { ArtifactProvenance } from './components/ArtifactProvenance';
import { AnswerDiagnostics } from './components/AnswerDiagnostics';
import { createTextPlayback } from './textPlayback';

const modeNames: Record<SourceMode, string> = { auto: '自动融合', papers: '仅依据论文', general: '通用回答' };
const defaultScope: ViewScope = { source_mode: 'auto', paper_ids: [], collection_id: null, library_scope: 'both' };
const taskNames: Record<TaskType, string> = { auto: '自动识别任务', chat: '研究讨论', qa: '论文问答', analysis: '分析论文', analysis_and_plan: '分析并给出复现计划', experiment_plan: '实验与复现计划', compare: '比较论文', extract_results: '提取实验结果', external_search: '发现外部论文', save_note: '保存研究笔记' };
const textError = (error: unknown) => error instanceof Error ? error.message : '请求未完成，请重试。';
type NewConversationRun = { conversationId: string; run: Run };

export default function App() {
  const navigate = useNavigate();
  const location = useLocation();
  const [session, setSession] = useState<Session | null>(null);
  const sessionRequest = useRef<Promise<Session> | null>(null);
  const [initialError, setInitialError] = useState('');
  const [papers, setPapers] = useState<Paper[]>([]);
  const [collections, setCollections] = useState<Collection[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [sidebar, setSidebar] = useState(true);
  const [notice, setNotice] = useState('');
  const [source, setSource] = useState<Source | null>(null);
  const [artifact, setArtifact] = useState<Artifact | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const newConversationRun = useRef<NewConversationRun | null>(null);
  const libraryView = location.pathname === '/library';
  const systemView = location.pathname === '/system-library';
  const settingsView = location.pathname === '/settings';
  const paperView = location.pathname.startsWith('/paper/');
  const conversationId = location.pathname.startsWith('/c/') ? location.pathname.split('/')[2] : undefined;
  const paperId = paperView ? location.pathname.split('/')[2] : undefined;

  const refresh = useCallback(async () => {
    const [p, c, h] = await Promise.all([api<Paper[]>('/papers?library_scope=both'), api<Collection[]>('/collections'), api<Conversation[]>('/conversations')]);
    setPapers(p); setCollections(c); setConversations(h);
  }, []);
  useEffect(() => {
    let active = true;
    sessionRequest.current ??= api<Session>('/session');
    sessionRequest.current.then(async s => { if (active) { setSession(s); await refresh(); } }).catch(error => { if (active) setInitialError(textError(error)); });
    return () => { active = false; };
  }, [refresh]);
  useEffect(() => { if (notice) { const timer = setTimeout(() => setNotice(''), 5000); return () => clearTimeout(timer); } }, [notice]);
  useEffect(() => { setSource(null); }, [location.pathname]);

  const openArtifact = useCallback(async (value: Artifact) => {
    try { setArtifact(await api<Artifact>(`/artifacts/${value.id}`)); } catch (error) { setNotice(textError(error)); }
  }, []);
  const removeConversation = async (id: string) => {
    if (!window.confirm('删除这段对话？此操作不会删除论文。')) return;
    try { await api(`/conversations/${id}`, { method: 'DELETE' }); await refresh(); if (conversationId === id) navigate('/'); } catch (error) { setNotice(textError(error)); }
  };
  const uploaded = async () => { await refresh(); setRefreshKey(n => n + 1); };

  if (!session) return <div className="boot"><div className="brand-mark"><BookOpen size={24} /></div><h1>PaperPilot</h1>{initialError ? <><p role="alert">{initialError}</p><button className="button primary" onClick={() => window.location.reload()}>重试连接</button><small>请确认 FastAPI 已在 8000 端口运行。</small></> : <p><LoaderCircle className="spin" size={16} /> 正在连接本地工作台</p>}</div>;

  return <div className={`app-shell ${sidebar ? '' : 'sidebar-collapsed'} ${source ? 'with-inspector' : ''}`}>
    {sidebar && <button className="mobile-scrim" aria-label="收起导航" onClick={() => setSidebar(false)} />}
    <aside className="sidebar">
      <div className="brand"><Link to="/" className="brand-link"><span className="brand-mark"><BookOpen size={21} /></span><strong>PaperPilot<span>RESEARCH WORKSPACE</span></strong></Link><button className="icon-button sidebar-toggle" title="收起侧栏" onClick={() => setSidebar(false)}><PanelLeftClose size={18} /></button></div>
      <Link to="/" className="new-chat" onClick={() => { if (location.pathname === '/') setRefreshKey(n => n + 1); }}><Plus size={18} />新建对话<span>＋</span></Link>
      <nav className="primary-nav"><Link to="/library" className={libraryView ? 'active' : ''}><Library size={18} />我的论文库<span className="count">{papers.filter(p => p.library_scope === 'personal').length}</span></Link><Link to="/system-library" className={systemView ? 'active' : ''}><BookOpen size={18} />系统论文库<span className="count">{papers.filter(p => p.library_scope === 'system').length}</span></Link></nav>
      <div className="sidebar-section"><span>最近对话</span><MoreHorizontal size={16} /></div>
      <div className="conversation-list">{conversations.length ? conversations.map(c => <div key={c.id} className={`conversation-item ${conversationId === c.id ? 'selected' : ''}`}><Link to={`/c/${c.id}`}><MessageSquare size={15} /><span>{c.title}</span></Link><button title="删除对话" aria-label={`删除对话 ${c.title}`} onClick={() => void removeConversation(c.id)}><Trash2 size={13} /></button></div>) : <p className="sidebar-empty">从一个问题开始，<br />逐步积累你的研究记录。</p>}</div>
      <div className="sidebar-footer"><Link to="/settings" className={settingsView ? 'active' : ''}><span className="profile-avatar">P</span><span><strong>本地研究空间</strong><small><i className={session.configured ? 'connected' : ''} />{session.configured ? 'DeepSeek 已配置' : '设置 DeepSeek API Key'}</small></span><Settings2 size={17} /></Link><div className="local-note"><ShieldCheck size={12} />密钥加密保存在本机</div></div>
    </aside>
    <main className="main-panel">
      <header className="topbar"><div><button className="icon-button reveal-sidebar" aria-label="打开导航" onClick={() => setSidebar(!sidebar)}><Menu size={19} /></button><span className="breadcrumb">工作空间 <ChevronRight size={13} /> <strong>{settingsView ? '连接与设置' : systemView ? '系统论文库' : libraryView ? '我的论文库' : paperView ? '论文详情' : '研究对话'}</strong></span></div><button className="model-status" onClick={() => navigate('/settings')}><i className={session.configured ? 'connected' : ''} />DeepSeek<ChevronDown size={13} /></button></header>
      {notice && <div className="toast" role="status">{notice}<button aria-label="关闭提示" onClick={() => setNotice('')}><X size={15} /></button></div>}
      {settingsView ? <Settings session={session} setSession={setSession} notify={setNotice} /> : libraryView || systemView ? <LibraryPage system={systemView} key={location.pathname + location.search} papers={papers} collections={collections} refresh={uploaded} notify={setNotice} openArtifact={openArtifact} /> : paperView && paperId ? <PaperPage id={paperId} papers={papers} openArtifact={openArtifact} notify={setNotice} refreshKey={refreshKey} updated={uploaded} /> : <Chat key={conversationId || `new-${refreshKey}`} id={conversationId} papers={papers} collections={collections} session={session} refresh={refresh} notify={setNotice} openSource={setSource} openArtifact={openArtifact} newConversationRun={newConversationRun} />}
    </main>
    {source && <aside className="inspector"><div className="inspector-title"><span><FileText size={17} />引用原文</span><button className="icon-button" aria-label="关闭引用" onClick={() => setSource(null)}><X size={19} /></button></div><div className="inspector-copy"><span className="eyebrow">SOURCE · {source.id}</span><h2>{source.title}</h2><div className="source-badges"><span>{source.source_kind === 'abstract' ? '公开摘要 / 元数据' : 'PDF 第 ' + source.page + ' 页'}</span><span className="tag">{source.library_scope === 'system' ? '系统论文库' : '我的论文库'}</span><span>原文已定位</span></div><blockquote>{source.quote}</blockquote><p className="verification-note">{source.claim_support_status === 'supported' ? '该引用通过本次回答的语义支持核验。' : source.claim_support_status === 'partial' ? '该引用仅支持相关回答的部分内容。' : '来源存在不等于结论正确，请结合原文检查。'}{source.claim_support_reason && <small>{source.claim_support_reason}</small>}</p>{source.has_pdf !== false ? <a className="text-link" href={'/api/v1/papers/' + source.paper_id + '/file#page=' + source.page} target="_blank" rel="noopener noreferrer">打开完整 PDF <ChevronRight size={14} /></a> : source.source_url && <a className="text-link" href={source.source_url} target="_blank" rel="noopener noreferrer">查看原始出版来源<ChevronRight size={14} /></a>}</div>{source.has_pdf !== false && <iframe title={source.title + ' 第 ' + source.page + ' 页'} src={'/api/v1/papers/' + source.paper_id + '/file#page=' + source.page + '&toolbar=0'} />}</aside>}
    {artifact && <Modal title={artifactNames[artifact.kind] || '研究成果'} close={() => setArtifact(null)}>
      <div className="artifact-toolbar">
        <a className="button secondary" href={`/api/v1/artifacts/${artifact.id}/download?format=md`}><ArrowDownToLine size={15} />下载 Markdown</a>
        <a className="button secondary" href={`/api/v1/artifacts/${artifact.id}/download?format=json`}>下载 JSON</a>
        {artifact.kind === 'plan' && artifact.paper_id && <a className="button secondary" href={`/api/v1/artifacts/${artifact.id}/download?format=zip`}>下载复现工程 ZIP</a>}
      </div>
      <ArtifactProvenance value={artifact} />
      <div className="artifact-preview"><Markdown>{artifact.markdown || ''}</Markdown></div>
    </Modal>}
  </div>;
}

function Chat({ id, papers, collections, session, refresh, notify, openSource, openArtifact, newConversationRun }: { id?: string; papers: Paper[]; collections: Collection[]; session: Session; refresh: () => Promise<void>; notify: (s: string) => void; openSource: (s: Source) => void; openArtifact: (a: Artifact) => void; newConversationRun: RefObject<NewConversationRun | null> }) {
  const navigate = useNavigate();
  const location = useLocation();
  const [messages, setMessages] = useState<Message[]>([]);
  const [title, setTitle] = useState('新对话');
  const [scope, setScope] = useState<ViewScope>({ ...defaultScope });
  const [input, setInput] = useState('');
  const [run, setRun] = useState<Run | null>(null);
  const [draft, setDraft] = useState('');
  const [playback] = useState(() => createTextPlayback(setDraft));
  const [reportDraft, setReportDraft] = useState(false);
  const [status, setStatus] = useState('正在准备');
  const [steps, setSteps] = useState<ToolStep[]>([]);
  const [taskType, setTaskType] = useState<TaskType>('auto');
  const [pendingArtifacts, setPendingArtifacts] = useState<Artifact[]>([]);
  const [draftFinished, setDraftFinished] = useState(false);
  const [sending, setSending] = useState(false);
  const [picker, setPicker] = useState(false);
  const [filter, setFilter] = useState('');
  const [loading, setLoading] = useState(Boolean(id));
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState('');
  const scrollPane = useRef<HTMLDivElement>(null);
  const followOutput = useRef(true);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const upload = useRef<HTMLInputElement>(null);
  const closeStream = useRef<(() => void) | null>(null);
  const active = useRef(true);
  const finished = useRef(false);
  const pendingRequest = useRef<{ signature: string; requestId: string; conversationId?: string } | null>(null);
  const busy = sending || Boolean(run);
  const generating = Boolean(run) && !draftFinished;
  const draftLabel = draftFinished
    ? (run ? '正在显示剩余正文' : '已保留当前输出')
    : (reportDraft ? '正在输出报告正文' : '流式生成中 · 引用待核验');

  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
      closeStream.current?.();
      playback.reset();
    };
  }, [playback]);
  useLayoutEffect(() => {
    const pane = scrollPane.current;
    if (pane && followOutput.current) pane.scrollTo({ top: pane.scrollHeight, behavior: 'instant' });
  }, [messages, draft, steps.length, pendingArtifacts.length, loading]);
  useEffect(() => {
    if (!id) {
      const params = new URLSearchParams(location.search);
      const selected = params.getAll('paper').filter(p => papers.some(x => x.id === p)).slice(0, 6);
      setScope(s => ({ ...s, paper_ids: selected, library_scope: ['personal', 'system', 'both'].includes(params.get('library_scope') || '') ? params.get('library_scope') as ViewScope['library_scope'] : 'both' }));
      const task = params.get('task');
      if (task) setInput(task);
      const requestedType = params.get('task_type');
      if (requestedType && requestedType in taskNames) setTaskType(requestedType as TaskType);
      return;
    }
    const controller = new AbortController();
    api<ConversationDetail>(`/conversations/${id}`, { signal: controller.signal }).then(value => {
      if (controller.signal.aborted) return;
      const newRun = newConversationRun.current?.conversationId === id ? newConversationRun.current.run : null;
      if (newRun) newConversationRun.current = null;
      // A first reply can finish before the new conversation loads. Play its
      // events instead of rendering it immediately in the message history.
      setMessages(newRun ? value.messages.slice(0, 1) : value.messages);
      setTitle(value.title);
      setScope({ ...defaultScope, ...value.settings });
      const currentRun = newRun ?? value.active_run;
      if (currentRun) {
        setRun(currentRun);
        attach(currentRun.id, id);
      }
    }).catch(e => { if (!controller.signal.aborted) setError(textError(e)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
    // Each mounted Chat owns exactly one conversation and stream.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  function attach(runId: string, conversationId: string) {
    closeStream.current?.(); finished.current = false;
    closeStream.current = subscribeRun(runId, (event: RunEvent) => {
      if (!active.current) return;
      const data = event.data;
      if (event.type === 'workflow_step') setStatus(String(data.title || '正在执行分析步骤'));
      if (event.type === 'status') setStatus(String(data.message || '正在处理'));
      setSteps(old => progressEvent(old, event));
      if (event.type === 'answer_start') {
        playback.reset();
        setReportDraft(data.presentation === 'report');
      }
      if (event.type === 'token' && typeof data.text === 'string') playback.append(data.text);
      if (event.type === 'answer_verified' && typeof data.content === 'string') playback.replace(data.content);
      if (event.type === 'run_outcome') setStatus(String(data.message || '正在检查完成情况'));
      if (event.type === 'artifact') setPendingArtifacts(old => old.some(a => a.id === data.id) ? old : [...old, data as unknown as Artifact]);
      if (['complete', 'failed', 'cancelled', 'interrupted'].includes(event.type) && !finished.current) {
        finished.current = true; closeStream.current?.(); setDraftFinished(true);
        if (event.type === 'failed' || event.type === 'interrupted') setError(String(data.message || '任务未完成，请重试。'));
        api<ConversationDetail>(`/conversations/${conversationId}`).then(value => {
          if (!active.current) return;
          const finalMessage = typeof data.message_id === 'string'
            ? value.messages.find(message => message.id === data.message_id)
            : value.messages.at(-1);
          if (finalMessage?.role === 'assistant') playback.replace(finalMessage.content);
          playback.finish(() => {
            if (!active.current) return;
            setMessages(value.messages);
            if (finalMessage?.role === 'assistant') {
              playback.reset();
              setSteps([]);
              setPendingArtifacts([]);
            }
            setRun(null);
          });
        }).catch(e => {
          if (!active.current) return;
          setError(`最终记录读取失败，已保留当前输出。${textError(e)}`);
          playback.finish(() => { if (active.current) setRun(null); });
        });
        void refresh().catch(e => notify(textError(e)));
      }
    }, closed => {
      if (active.current && !finished.current) {
        setStatus(closed ? '事件连接已关闭，请刷新页面查看任务状态' : '连接暂时中断，正在重新连接；任务不会重复提交');
        if (closed) setError('无法继续订阅任务，请刷新页面重新连接。');
      }
    });
  }

  async function send(event?: FormEvent) {
    event?.preventDefault();
    const text = input.trim();
    if (!text || busy || uploading) return;
    if (!session.configured) { setError('请先在设置中填入自己的 DeepSeek API Key。'); return; }
    setSending(true); setError('');
    try {
      const payload = { message: text, ...scope, task_type: taskType, paper_ids: scope.paper_ids.filter(p => papers.some(x => x.id === p)) };
      const signature = JSON.stringify(payload);
      if (pendingRequest.current?.signature !== signature) pendingRequest.current = { signature, requestId: crypto.randomUUID(), conversationId: id };
      const request = pendingRequest.current;
      let conversationId = request.conversationId;
      if (!conversationId) {
        const value = await api<Conversation>('/conversations', { method: 'POST', body: JSON.stringify({ title: text.slice(0, 36) }) });
        conversationId = value.id;
        request.conversationId = conversationId;
      }
      const result = await api<Run>(`/conversations/${conversationId}/runs`, { method: 'POST', body: JSON.stringify({ ...payload, request_id: request.requestId }) });
      if (!active.current) return;
      pendingRequest.current = null;
      followOutput.current = true;
      setInput(''); setTaskType('auto'); setSteps([]); setPendingArtifacts([]); setDraftFinished(false); setReportDraft(false);
      if (!id) {
        newConversationRun.current = { conversationId, run: result };
        navigate(`/c/${conversationId}`);
        void refresh().catch(e => notify(textError(e)));
      }
      else {
        setMessages(old => [...old, { id: `pending-${result.id}`, role: 'user', content: text, created_at: new Date().toISOString(), metadata: {} }]);
        setRun(result);
        playback.reset();
        setStatus('任务已开始');
        attach(result.id, conversationId);
      }
    } catch (e) { setError(textError(e)); }
    finally { if (active.current) setSending(false); }
  }

  async function uploadPdf(files: FileList | null) {
    if (!files?.length) return;
    setUploading(true); setError('');
    try {
      const ids = [...scope.paper_ids];
      for (const file of Array.from(files).slice(0, 6)) {
        if (file.size > 20 * 1024 * 1024) throw new Error('每篇 PDF 不能超过 20 MB。');
        const form = new FormData(); form.append('file', file); form.append('collection_id', scope.collection_id || 'library');
        const p = await api<Paper>('/papers', { method: 'POST', body: form });
        if (!ids.includes(p.id)) ids.push(p.id);
      }
      setScope(s => ({ ...s, paper_ids: ids.slice(0, 6) })); await refresh(); notify('论文已入库，并已加入本次对话范围。');
    } catch (e) { setError(textError(e)); }
    finally { setUploading(false); if (upload.current) upload.current.value = ''; }
  }

  async function rename() {
    if (!id) return;
    const value = window.prompt('对话名称', title);
    if (!value?.trim()) return;
    try { await api(`/conversations/${id}`, { method: 'PATCH', body: JSON.stringify({ name: value.trim().slice(0, 100) }) }); setTitle(value.trim()); await refresh(); } catch (e) { notify(textError(e)); }
  }

  // Rendering a few new characters should not reparse all earlier reports.
  const messageHistory = useMemo(() => messages.map(message => <article className={`message message-${message.role}`} key={message.id}>
    {message.role === 'assistant' && <div className="assistant-label"><span className="assistant-avatar"><BookOpen size={15} /></span>PaperPilot<span>{message.metadata.basis === 'paper' ? '论文依据' : message.metadata.basis === 'mixed' ? '论文与背景知识' : message.metadata.basis === 'external_metadata' ? '学术检索元数据' : message.metadata.basis === 'artifact' ? '分析流程结果' : '背景知识 / 研究建议'}</span></div>}
    <Markdown onSource={referenceId => { const value = message.metadata.sources?.find(s => s.id === referenceId); if (value) openSource(value); else notify('这条引用不可用，请查看来源列表。'); }}>{message.content}</Markdown>
    {message.metadata.notice && <p className="answer-notice"><ShieldCheck size={13} />{message.metadata.notice}</p>}
    {message.role === 'assistant' && <AnswerDiagnostics metadata={message.metadata} />}
    {Boolean(message.metadata.sources?.length) && <div className="source-list">{message.metadata.sources?.map(s => <button key={s.id} onClick={() => openSource(s)}><span>{s.id.replace('S', '')}</span><FileText size={13} /><strong>{s.title}</strong><small>{s.source_kind === 'abstract' ? '摘要' : 'p.' + s.page}</small></button>)}</div>}
    {message.metadata.artifacts?.map(a => <ArtifactCard key={a.id} value={a} open={openArtifact} />)}
    {message.metadata.external_papers && <div className="discovery-results">{message.metadata.external_papers.map(p => <article key={p.external_id}><a href={p.url || p.doi} target="_blank" rel="noopener noreferrer"><strong>{p.title}</strong><ChevronRight size={14} /></a><small>{p.provider || '学术记录'} · {p.year || '年份未提供'} · {externalPaperCitation(p)} · 未读全文</small><SaveReferenceButton paper={p} /></article>)}</div>}
    {message.role === 'assistant' && <div className="message-actions"><button title="导出这条回答" onClick={() => downloadMessage(message.content)}><ArrowDownToLine size={14} /></button>{message.metadata.usage && <span>{message.metadata.usage.calls} 次模型请求 · {message.metadata.usage.reported_calls === message.metadata.usage.calls ? `${message.metadata.usage.input_tokens + message.metadata.usage.output_tokens} tokens` : '部分 Token 用量未返回'}</span>}</div>}
  </article>), [messages, notify, openArtifact, openSource]);

  const selected = papers.filter(p => scope.paper_ids.includes(p.id));
  return <section className={`chat-page ${messages.length || run || loading ? 'has-messages' : 'is-empty'}`}>
    {(messages.length > 0 || id) && <div className="conversation-heading"><button onClick={() => void rename()} title="重命名对话">{title}<ChevronDown size={14} /></button><span>{modeNames[scope.source_mode]}</span></div>}
    <div className="chat-scroll" ref={scrollPane} onScroll={e => {
      const { scrollHeight, scrollTop, clientHeight } = e.currentTarget;
      followOutput.current = scrollHeight - scrollTop - clientHeight < 96;
    }}>
      {loading ? <div className="loading-state"><LoaderCircle className="spin" size={20} />读取研究记录</div> : !messages.length && !run ? <div className="welcome"><div className="welcome-label"><span className="mini-line" /> YOUR RESEARCH, CONNECTED</div><div className="welcome-emblem"><BookOpen size={32} strokeWidth={1.35} /></div><h1>从一个问题，<br />走向更清晰的见解。</h1><p>直接讨论研究问题，或上传论文，让每个结论都有迹可循。</p><div className="starter-grid">{[
        ['理解一个概念', '解释 RAG 与微调的区别，以及各自适合的场景。', '不必上传论文'],
        ['深入阅读论文', '请分析选中论文的研究问题、贡献、方法和实验，并提供原文依据。', '连接观点与证据'],
        ['设计一个实验', '我只有一张 8GB 显卡，请帮我设计一个比较不同 RAG 检索策略的小实验。', '从假设到验证'],
      ].map(([label, prompt, hint]) => <button key={label} onClick={() => { setInput(prompt); textarea.current?.focus(); }}><span>{label}<ChevronRight size={14} /></span><small>{hint}</small></button>)}</div></div> : messageHistory}
      {(run || draft || pendingArtifacts.length > 0) && <article className="message message-assistant">
        <div className="assistant-label"><span className="assistant-avatar"><BookOpen size={15} /></span>PaperPilot<span className="working-indicator">{generating ? '处理中' : run ? '正在显示回复' : '保留的输出'}</span></div>
        <div className="run-status">{generating && <LoaderCircle size={14} className="spin" />}{status}</div>
        {steps.length > 0 && <details className="tool-progress" open={!draft}>
          <summary>{steps.filter(x => !['running', 'preparing'].includes(x.status)).length}/{steps.length} 项操作已结束</summary>
          {steps.map(step => <div key={step.id} className={`step-${step.status}`}>{['running', 'preparing'].includes(step.status) && generating ? <LoaderCircle size={13} className="spin" /> : step.status === 'failed' ? <X size={13} /> : <Check size={13} />}<span>{step.title} · {stepNames[step.status] || step.status}{step.message && <small>{step.message}</small>}</span></div>)}
        </details>}
        {draft && <div className="stream-draft">
          <Markdown>{draft}</Markdown>
          <span className="draft-label">{draftLabel}</span>
        </div>}
        {run && draftFinished && <button type="button" className="text-link" onClick={playback.showAll}>显示全文</button>}
        {pendingArtifacts.map(a => <ArtifactCard key={a.id} value={a} open={openArtifact} />)}
      </article>}
    </div>
    <div className="composer-wrap">
      {error && <div className="inline-error" role="alert"><span>{error}</span>{!session.configured && <Link to="/settings">前往设置</Link>}<button aria-label="关闭错误" onClick={() => setError('')}><X size={14} /></button></div>}
      <div className="scope-chips">{selected.map(p => <span key={p.id}><FileText size={12} />{p.title}<button aria-label={`移除 ${p.title}`} disabled={busy} onClick={() => setScope(s => ({ ...s, paper_ids: s.paper_ids.filter(x => x !== p.id) }))}><X size={12} /></button></span>)}{!selected.length && papers.length > 0 && scope.source_mode !== 'general' && <small><Library size={12} />可检索{scope.collection_id ? collections.find(c => c.id === scope.collection_id)?.name : scope.library_scope === 'personal' ? '我的论文库' : scope.library_scope === 'system' ? '系统论文库' : '个人与系统论文库'}，无需重新上传</small>}</div>
      <form className="composer" onSubmit={event => void send(event)}>
        <textarea ref={textarea} value={input} maxLength={8000} disabled={sending} placeholder={uploading ? '正在提取 PDF 并建立本地索引…' : '提出问题，或选择论文开始研究…'} onChange={e => { setInput(e.target.value); e.target.style.height = 'auto'; e.target.style.height = `${Math.min(e.target.scrollHeight, 180)}px`; }} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send(); } }} rows={2} />
        <label className="task-selector">研究任务<select aria-label="研究任务" value={taskType} disabled={busy} onChange={e => setTaskType(e.target.value as TaskType)}>{Object.entries(taskNames).map(([key, name]) => <option key={key} value={key}>{name}</option>)}</select></label>
        <div className="composer-bottom"><div className="composer-controls"><button type="button" className="icon-button attach-button" disabled={busy || uploading} title="上传 PDF" onClick={() => upload.current?.click()}>{uploading ? <LoaderCircle size={18} className="spin" /> : <Paperclip size={19} />}</button><input ref={upload} type="file" accept=".pdf,application/pdf" multiple hidden onChange={e => void uploadPdf(e.target.files)} /><button type="button" className="select-pill" disabled={busy} onClick={() => setPicker(true)}><BookOpen size={14} />选择论文<ChevronDown size={12} /></button><label className="mode-control"><select aria-label="回答来源" disabled={busy} value={scope.source_mode} onChange={e => setScope(s => ({ ...s, source_mode: e.target.value as SourceMode }))}>{Object.entries(modeNames).map(([key, name]) => <option key={key} value={key}>{name}</option>)}</select></label></div>
          {run && generating ? <button type="button" className="send-button stop" aria-label="停止生成" onClick={() => { void api(`/runs/${run.id}/cancel`, { method: 'POST' }).catch(e => setError(textError(e))); }}><Square size={15} fill="currentColor" /></button> : <button type="submit" className="send-button" aria-label="发送问题" disabled={!input.trim() || busy || uploading}>{busy ? <LoaderCircle size={18} className="spin" /> : <ArrowUp size={20} />}</button>}
        </div>
      </form><div className="composer-caption"><span>Enter 发送 · Shift + Enter 换行</span><span>论文事实可核对，研究建议需验证</span></div>
    </div>
    {picker && <Modal title="选择对话资料" close={() => setPicker(false)}><p className="muted">最多选择 6 篇。未选具体论文时，检索所选知识库范围。</p><label className="field">知识库范围<select value={scope.library_scope} onChange={e => { const library_scope = e.target.value as ViewScope['library_scope']; setScope(s => ({ ...s, library_scope, collection_id: null, paper_ids: s.paper_ids.filter(id => library_scope === 'both' || papers.find(p => p.id === id)?.library_scope === library_scope) })); }}><option value="both">我的论文库 + 系统论文库</option><option value="personal">仅我的论文库</option><option value="system">仅系统论文库</option></select></label><div className="search-field"><Search size={16} /><input value={filter} onChange={e => setFilter(e.target.value)} placeholder="搜索论文标题" /></div><label className="field">未选论文时的检索范围<select disabled={scope.library_scope === 'system'} value={scope.collection_id || ''} onChange={e => setScope(s => ({ ...s, collection_id: e.target.value || null }))}><option value="">全部论文库</option>{collections.filter(c => c.scope === 'personal').map(c => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label><div className="paper-picker">{papers.filter(p => (scope.library_scope === 'both' || p.library_scope === scope.library_scope)).filter(p => `${p.title} ${p.filename}`.toLowerCase().includes(filter.toLowerCase())).map(p => <label key={p.id}><input type="checkbox" checked={scope.paper_ids.includes(p.id)} disabled={!scope.paper_ids.includes(p.id) && scope.paper_ids.length >= 6} onChange={e => setScope(s => ({ ...s, paper_ids: e.target.checked ? [...s.paper_ids, p.id] : s.paper_ids.filter(x => x !== p.id) }))} /><FileText size={17} /><span>{p.title}<small>{p.library_scope === 'system' ? '系统只读' : '个人资料'} · {p.has_pdf ? p.indexed_pages + ' 页已入库' : '仅摘要/元数据'}</small></span></label>)}{!papers.length && <div className="empty-small">还没有论文。关闭后可通过附件按钮上传。</div>}</div><div className="modal-actions"><button className="button secondary" onClick={() => setScope(s => ({ ...s, paper_ids: [] }))}>取消选择</button><button className="button primary" onClick={() => setPicker(false)}>完成</button></div></Modal>}
  </section>;
}

function Settings({ session, setSession, notify }: { session: Session; setSession: (s: Session) => void; notify: (s: string) => void }) {
  const [key, setKey] = useState('');
  const [model, setModel] = useState(session.model);
  const [pending, setPending] = useState<'save' | 'clear' | null>(null);
  const canSave = Boolean(model.trim()) && (Boolean(key.trim()) || (session.configured && model.trim() !== session.model));

  async function save(event: FormEvent) {
    event.preventDefault();
    if (pending || !canSave) return;
    setPending('save');
    try {
      const value = await api<Session>('/session/credentials', {
        method: 'PUT',
        body: JSON.stringify({ api_key: key.trim() || undefined, model: model.trim() }),
      });
      setSession(value);
      setModel(value.model);
      setKey('');
      notify('DeepSeek 配置已加密保存，刷新后会自动恢复。');
    } catch (error) {
      notify(textError(error));
    } finally {
      setPending(null);
    }
  }

  async function clear() {
    if (pending) return;
    setPending('clear');
    try {
      const value = await api<Session>('/session/credentials', { method: 'DELETE' });
      setSession(value);
      setModel(value.model);
      setKey('');
      notify('已清除 DeepSeek 配置。');
    } catch (error) {
      notify(textError(error));
    } finally {
      setPending(null);
    }
  }

  return <section className="page-container settings-page">
    <div className="page-heading"><div><span className="eyebrow">A WORKSPACE THAT STAYS YOURS</span><h1>连接与设置</h1><p>使用自己的 DeepSeek 账户，连接你的研究工作台。</p></div></div>
    <div className="settings-card">
      <div className="settings-card-heading">
        <span className="settings-icon"><KeyRound size={21} /></span>
        <div><h2>DeepSeek API</h2><p>官方接口 · https://api.deepseek.com</p></div>
        <span className={session.configured ? 'connection-badge yes' : 'connection-badge'}>{session.configured ? '已配置' : '未配置'}</span>
      </div>
      <form onSubmit={event => void save(event)}>
        <label className="field">API Key
          <input type="password" autoComplete="off" value={key} maxLength={512} placeholder={session.configured ? '密钥已保存，输入新密钥可替换' : '填入你自己的 API Key'} onChange={e => setKey(e.target.value)} required={!session.configured} disabled={pending !== null} />
          <small>{session.configured ? '只修改模型时，API Key 一栏留空即可。' : '保存后，同一浏览器刷新或重新打开工作台时会自动恢复配置。'}</small>
        </label>
        <label className="field">模型名称
          <input value={model} maxLength={100} onChange={e => setModel(e.target.value)} list="models" required disabled={pending !== null} />
          <datalist id="models"><option value="deepseek-flash" /><option value="deepseek-v4-pro" /><option value="deepseek-chat" /></datalist>
          <small>使用你账户已开通的模型 ID。默认关闭思考模式。</small>
        </label>
        <div className="settings-buttons">
          <button type="submit" className="button primary" disabled={pending !== null || !canSave}>{pending === 'save' && <LoaderCircle size={15} className="spin" />}保存配置</button>
          {session.configured && <button type="button" className="button secondary" disabled={pending !== null} onClick={() => void clear()}>{pending === 'clear' && <LoaderCircle size={15} className="spin" />}清除配置</button>}
        </div>
      </form>
      <p className="settings-help">还没有密钥？<a href="https://platform.deepseek.com/api_keys" target="_blank" rel="noopener noreferrer">前往 DeepSeek 创建<ChevronRight size={13} /></a></p>
    </div>
    <div className="settings-info"><ShieldCheck size={19} /><div><h3>本地单人工作空间</h3><p>论文、历史对话和分析结果保存在本机。基础版未包含多人登录与权限系统，请保持仅本机访问。</p><p>Agent 通过工具读取资料和生成方案，不会运行论文代码。通用知识、论文依据与实验建议会分别标注。</p><small>Agent Runtime：{session.engine} · FastAPI · React</small></div></div>
  </section>;
}
