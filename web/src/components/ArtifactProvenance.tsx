import type { Artifact } from '../types';

export function ArtifactProvenance({ value }: { value: Artifact }) {
  const data = value.payload || {};
  const version = data.workflow_version;
  const profile = data.document_profile as { display_title?: string; type_label?: string } | undefined;
  return <div className="document-profile">{profile?.display_title && <strong>{profile.display_title} · {profile.type_label}</strong>}{version != null && <small>分析流程版本：{String(version)}</small>}{data.planning_depth != null && <small>规划方式：{data.planning_depth === 'light' ? '轻量按需读文' : '基于完整分析的深度规划'}</small>}{data.quality_status != null && <small>报告状态：{data.quality_status === 'ready' ? '已完成流程检查' : '存在待核对内容'}</small>}{data.scope_notice != null && <small>{String(data.scope_notice)}</small>}</div>;
}
