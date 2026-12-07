export type SourceMode = 'auto' | 'papers' | 'general';
export type ViewScope = { source_mode: SourceMode; paper_ids: string[]; collection_id: string | null; library_scope: 'personal' | 'system' | 'both' };
export type Session = { configured: boolean; model: string; workspace: string; engine: string };
export type Collection = { id: string; name: string; paper_count: number; scope: 'personal' | 'system' };
export type Paper = {
  id: string; title: string; filename: string; collection_id: string;
  total_pages: number; indexed_pages: number; character_count: number; created_at: string;
  library_scope: 'personal' | 'system'; read_only: boolean; has_pdf: boolean; full_text_status: 'full_text' | 'abstract' | 'metadata';
  metadata: { year?: number; authors?: string[]; topic?: string; citation_count?: number; citation_checked_at?: string; source_url?: string; abstract?: string; license_reported?: string };
};
export type Conversation = { id: string; title: string; created_at: string; updated_at: string; settings: Partial<ViewScope> };
export type Source = {
  id: string; paper_id: string; title: string; page: number; quote: string; chunk_id: string;
  source_match_status: 'exact' | 'fuzzy' | 'not_found';
  claim_support_status?: 'supported' | 'partial' | 'unsupported' | 'uncertain';
  claim_support_reason?: string;
  library_scope?: 'personal' | 'system'; source_kind?: 'pdf' | 'abstract'; has_pdf?: boolean; source_url?: string;
};
export type Artifact = { id: string; title: string; kind: string; paper_id: string | null; markdown?: string; payload?: Record<string, unknown> };
export type Message = {
  id: string; role: 'user' | 'assistant'; content: string; created_at: string;
  metadata: { sources?: Source[]; artifacts?: Artifact[]; basis?: string; external_papers?: ExternalPaper[]; notice?: string; usage?: { calls: number; input_tokens: number; output_tokens: number; reported_calls?: number } };
};
export type Run = { id: string; status: string; error?: string | null };
export type ConversationDetail = Conversation & { messages: Message[]; active_run: Run | null };
export type RunEvent = { type: string; data: Record<string, unknown>; seq: number };
export type Note = { id: string; title: string; content: string; paper_ids: string[]; created_at: string; updated_at?: string };
export type ExternalPaper = { external_id: string; title: string; authors: string[]; year: number | null; citation_count: number | null; citation_source: string | null; provider: string; checked_at: string; url?: string; doi?: string; open_access: boolean };
export type Workflow = { id: string; paper_id: string; focus: string; model: string; status: string; quality: string; last_node: string; error?: string };
