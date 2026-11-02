import { useRef, useState } from 'react';
import { ArrowDown, ArrowUp, Download, FileText, UploadCloud } from 'lucide-react';
import { accepts, categories, errorMessage, inspectLocalFile, invoke, labels, pageUsage, uploadFile, type Category, type StudyFile, type UploadTicket } from '@/lib/examflow';

type PendingFile = { key: string; category: Category; file: File; pages: number | null; status: 'checking' | 'pending' | 'uploading' | 'failed'; error: string; progress: number; ticket?: UploadTicket };
// 비보안 컨텍스트(HTTP 접속)에서는 crypto.randomUUID가 없으므로 대기 파일 키를 안전하게 대체 생성한다.
let keySeed = 0;
function newKey(): string {
  const webCrypto = typeof globalThis.crypto === 'undefined' ? undefined : globalThis.crypto;
  if (webCrypto && typeof webCrypto.randomUUID === 'function') return webCrypto.randomUUID();
  if (webCrypto && typeof webCrypto.getRandomValues === 'function') {
    const bytes = webCrypto.getRandomValues(new Uint8Array(16));
    return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
  }
  keySeed += 1;
  return `pending-${Date.now()}-${keySeed}`;
}
export function useFileManager(initial: StudyFile[] = []) {
  const [saved, setSaved] = useState(initial);
  const [pending, setPending] = useState<PendingFile[]>([]);
  const [busy, setBusy] = useState(false);
  const [errors, setErrors] = useState<Partial<Record<Category, string>>>({});
  const [notice, setNotice] = useState('');
  const lock = useRef(false);
  const queue = useRef<PendingFile[]>([]);
  function changeQueue(update: (items: PendingFile[]) => PendingFile[]) { queue.current = update(queue.current); setPending(queue.current); }
  function patch(key: string, fields: Partial<PendingFile>) { changeQueue(items => items.map(item => item.key === key ? { ...item, ...fields } : item)); }
  async function add(category: Category, files: File[]) {
    setErrors(x => ({ ...x, [category]: '' })); setNotice('');
    const additions = files.map(file => ({ key: newKey(), category, file, pages: null, status: 'checking' as const, error: '', progress: 0 }));
    changeQueue(items => [...items, ...additions]);
    for (const item of additions) {
      try { patch(item.key, { pages: await inspectLocalFile(item.file, category), status: 'pending' }); }
      catch (e) { patch(item.key, { status: 'failed', error: errorMessage(e) }); }
    }
  }
  function validate() {
    const result: Partial<Record<Category, string>> = {};
    for (const category of categories) {
      const items = queue.current.filter(p => p.category === category);
      const usage = pageUsage(category, saved.filter(f => f.category === category).reduce((n, f) => n + f.pdf_pages, 0), items.reduce((n, f) => n + (f.pages ?? 0), 0));
      if (items.some(p => p.status === 'checking')) result[category] = '파일 검사 완료 후 저장해 주세요.';
      else if (usage.over) result[category] = `${labels[category]} PDF 한도인 100페이지를 ${usage.over}페이지 초과했습니다. 일부 파일을 제외하거나 삭제한 뒤 다시 업로드해 주세요. 기존 파일은 유지됩니다.`;
    }
    setErrors(result);
    return Object.keys(result).length === 0;
  }
  async function save(projectId: number, category?: Category, onlyKey?: string) {
    if (lock.current) return false;
    lock.current = true; setBusy(true); setNotice('');
    let succeeded = 0; let failed = 0;
    try {
      const latest = await invoke<{ files: StudyFile[] }>(`/projects/${projectId}`);
      setSaved(latest.files);
      const selected = queue.current.filter(p => (!category || p.category === category) && (!onlyKey || p.key === onlyKey));
      for (const item of selected) {
        if (item.status === 'checking') { failed++; continue; }
        const c = item.category;
        try {
          patch(item.key, { status: 'uploading', error: '', progress: 0 });
          const pages = await inspectLocalFile(item.file, c);
          patch(item.key, { pages });
          const usage = pageUsage(c, latest.files.filter(f => f.category === c).reduce((n, f) => n + f.pdf_pages, 0), pages ?? 0);
          if (usage.over) throw new Error(`${labels[c]} PDF 한도인 100페이지를 ${usage.over}페이지 초과했습니다. 일부 파일을 제외하거나 삭제한 뒤 다시 업로드해 주세요.`);
          const record = await uploadFile(projectId, c, item.file, item.ticket, ticket => patch(item.key, { ticket }), progress => patch(item.key, { progress }));
          latest.files = [...latest.files.filter(f => f.id !== record.id), record];
          setSaved([...latest.files]);
          changeQueue(items => items.filter(p => p.key !== item.key));
          succeeded++;
        } catch (e) {
          const current = queue.current.find(p => p.key === item.key);
          patch(item.key, { status: 'failed', error: errorMessage(e), ticket: current?.ticket?.transferred ? current.ticket : undefined });
          setErrors(x => ({ ...x, [c]: `${item.file.name}: ${errorMessage(e)}` }));
          failed++;
        }
      }
      if (succeeded) setNotice(`${succeeded}개 파일 저장 완료${failed ? ` · ${failed}개 파일은 실패 항목에서 다시 시도할 수 있습니다.` : ''}`);
      return failed === 0;
    } catch (e) { setErrors(x => ({ ...x, [category || 'material']: errorMessage(e) })); return false; }
    finally { lock.current = false; setBusy(false); }
  }
  async function remove(projectId: number, file: StudyFile) {
    if (lock.current || !window.confirm(`${file.file_name} 첨부를 삭제할까요? 다른 파일과 프로젝트는 유지됩니다.`)) return;
    lock.current = true; setBusy(true);
    try { await invoke(`/projects/${projectId}/files/${file.id}`, 'DELETE'); setSaved(items => items.filter(f => f.id !== file.id)); setErrors(x => ({ ...x, [file.category]: '' })); setNotice('선택한 첨부를 삭제했습니다.'); }
    catch (e) { setErrors(x => ({ ...x, [file.category]: errorMessage(e) })); }
    finally { lock.current = false; setBusy(false); }
  }
  async function moveSaved(projectId: number, category: Category, index: number, direction: number) {
    if (lock.current) return;
    const group = saved.filter(f => f.category === category);
    const target = index + direction;
    if (target < 0 || target >= group.length) return;
    [group[index], group[target]] = [group[target], group[index]];
    lock.current = true; setBusy(true);
    try { await invoke(`/projects/${projectId}/file-order`, 'PUT', { category, file_ids: group.map(f => f.id) }); setSaved(items => [...items.filter(f => f.category !== category), ...group]); }
    catch (e) { setErrors(x => ({ ...x, [category]: errorMessage(e) })); }
    finally { lock.current = false; setBusy(false); }
  }
  function movePending(category: Category, index: number, direction: number) {
    const group = queue.current.filter(p => p.category === category); const target = index + direction;
    if (target < 0 || target >= group.length) return;
    [group[index], group[target]] = [group[target], group[index]];
    changeQueue(items => [...items.filter(p => p.category !== category), ...group]);
  }
  return { saved, setSaved, pending, busy, errors, notice, add, validate, save, remove, moveSaved, movePending, drop: (key: string) => changeQueue(items => items.filter(p => p.key !== key)) };
}
export type FileManager = ReturnType<typeof useFileManager>;
export default function FileArea({ category, manager, projectId, disabled = false }: { category: Category; manager: FileManager; projectId?: number; disabled?: boolean }) {
  const { saved, pending, busy } = manager;
  const stored = saved.filter(f => f.category === category);
  const queued = pending.filter(f => f.category === category);
  const usage = pageUsage(category, stored.reduce((n, f) => n + f.pdf_pages, 0), queued.reduce((n, f) => n + (f.pages ?? 0), 0));
  const blocked = busy || disabled;
  async function download(file: StudyFile) {
    try { const response = await invoke<{ download_url: string }>(`/files/${file.id}/download`); window.open(response.download_url, '_blank', 'noopener,noreferrer'); }
    catch (e) { window.alert(errorMessage(e)); }
  }
  return <div className="file-area" data-category={category}>
    {usage.limit !== null && <div className={`page-meter ${usage.over ? 'over' : ''}`} aria-live="polite"><strong>{labels[category]}: {usage.saved} / 100페이지 저장</strong><span>새 PDF {usage.added}페이지 · 예상 총합 {usage.total}페이지 · 잔여 {usage.remaining}페이지{usage.over > 0 && ` · 초과 ${usage.over}페이지`}</span><small>이 영역에서만 합산 · TXT 제외{queued.some(item => item.file.name.toLowerCase().endsWith('.pdf') && item.pages === null) ? ' · 미확인 PDF는 서버 저장 시 검증되므로 예상 합계에 아직 포함되지 않습니다.' : ''}</small></div>}
    <label className="upload-zone"><UploadCloud size={27}/><strong>클릭해서 파일 추가 · 여러 파일 선택 가능</strong><span>{accepts[category].replaceAll('.', '').replaceAll(',', ' · ').toUpperCase()} · 파일당 최대 50MB</span><input aria-label={`${labels[category]} 파일 추가`} type="file" disabled={blocked} multiple accept={accepts[category]} onChange={e => { void manager.add(category, Array.from(e.target.files || [])); e.target.value = ''; }}/></label>
    {stored.length > 0 && <><h4 className="file-group-title">서버에 저장된 파일</h4>{stored.map((file, index) => <div className="file-row" key={file.id}><FileText size={17}/><span><strong>{file.file_name}</strong><small>저장 완료 · {(file.size / 1024 / 1024).toFixed(2)} MB{file.pdf_pages ? ` · ${file.pdf_pages}페이지` : ''}</small></span><div className="file-actions"><button type="button" className="icon-button" disabled={blocked || index === 0} aria-label={`${file.file_name} 위로`} onClick={() => manager.moveSaved(projectId!, category, index, -1)}><ArrowUp size={15}/></button><button type="button" className="icon-button" disabled={blocked || index === stored.length - 1} aria-label={`${file.file_name} 아래로`} onClick={() => manager.moveSaved(projectId!, category, index, 1)}><ArrowDown size={15}/></button><button type="button" className="icon-button" aria-label={`${file.file_name} 다운로드`} onClick={() => download(file)}><Download size={15}/></button><button type="button" className="text-button" disabled={blocked} onClick={() => manager.remove(projectId!, file)}>삭제</button></div></div>)}</>}
    {queued.length > 0 && <><h4 className="file-group-title">새 파일 · 업로드 대기 / 실패</h4>{queued.map((item, index) => <div className="file-row" key={item.key}><FileText size={17}/><span><strong>{item.file.name}</strong><small>{item.status === 'checking' ? '페이지 검사 중…' : item.status === 'uploading' ? `저장 중 ${item.progress}%` : item.status === 'failed' ? '저장 실패 · 기존 파일 유지' : '업로드 대기'} · {item.file.name.toLowerCase().endsWith('.pdf') ? (item.pages === null ? '페이지 수 서버 확인 예정' : `${item.pages} PDF 페이지`) : 'PDF 페이지 제한과 무관'}</small>{item.status === 'uploading' && <progress max={100} value={item.progress} aria-label="업로드 진행률"/>}{item.error && <span className="file-error" role="alert">{item.error}</span>}</span><div className="file-actions"><button type="button" className="icon-button" disabled={blocked || index === 0} aria-label={`${item.file.name} 대기 순서 위로`} onClick={() => manager.movePending(category, index, -1)}><ArrowUp size={15}/></button><button type="button" className="icon-button" disabled={blocked || index === queued.length - 1} aria-label={`${item.file.name} 대기 순서 아래로`} onClick={() => manager.movePending(category, index, 1)}><ArrowDown size={15}/></button>{projectId && item.status === 'failed' && <button type="button" className="text-button" disabled={blocked} onClick={() => manager.save(projectId, category, item.key)}>재시도</button>}<button type="button" className="text-button" disabled={blocked} onClick={() => manager.drop(item.key)}>제외</button></div></div>)}</>}
    {usage.over > 0 && <div className="error-box" role="alert">{labels[category]} PDF 한도인 100페이지를 {usage.over}페이지 초과했습니다. 일부 파일을 제외하거나 삭제한 뒤 다시 업로드해 주세요.</div>}
    {manager.errors[category] && <div className="error-box" role="alert">{manager.errors[category]}</div>}
    {projectId && queued.length > 0 && <button type="button" className="btn secondary" disabled={blocked || queued.some(p => p.status === 'checking')} onClick={() => manager.save(projectId, category)}>이 영역 대기·실패 파일 저장</button>}
  </div>;
}
