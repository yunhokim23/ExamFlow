import { client } from './api';
import { getDocument, GlobalWorkerOptions } from 'pdfjs-dist';
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
GlobalWorkerOptions.workerSrc = pdfWorkerUrl;
export type Category = 'material' | 'transcript' | 'exam';
export const categories: Category[] = ['material', 'transcript', 'exam'];
export const accepts = { material: '.pdf,.txt', transcript: '.txt,.mp3,.wav,.m4a,.mp4,.webm', exam: '.pdf,.txt' };
export type Project = { id: number; title: string; question_types: string[]; learner_level: string; emphasis: string; status: string; created_at: string };
export type StudyFile = { id: number; project_id: number; category: string; file_name: string; size: number; pdf_pages: number };
export const labels: Record<string, string> = { ox: 'O/X', multiple: '객관식', essay: '서술형', material: '학습자료', transcript: '강의내용', exam: '시험정보' };
export const API_BASE = (import.meta.env.VITE_EXAMFLOW_API_BASE as string | undefined) || '/api/v1/examflow';
export async function invoke<T>(url: string, method = 'GET', data: unknown = {}): Promise<T> {
  const response = await client.apiCall.invoke({ url: `${API_BASE}${url}`, method, data });
  return response.data as T;
}
export function errorMessage(e: unknown): string {
  const error = e as { response?: { data?: { detail?: unknown } }; data?: { detail?: unknown }; message?: string };
  const detail = error?.response?.data?.detail || error?.data?.detail;
  return typeof detail === 'string' ? detail : error?.message || '요청을 처리하지 못했습니다. 다시 시도해 주세요.';
}
/**
 * Local page counting is a convenience, not an upload prerequisite.
 * In an embedded App Viewer, PDF.js's worker can fail to start even when a
 * valid PDF can be read by the backend (PyMuPDF). Return null in that case
 * and let the backend verify the uploaded bytes and enforce the page limit.
 * A zero-page PDF is never represented by 0 here: null means "unknown".
 */
export async function inspectLocalFile(file: File, category: Category): Promise<number | null> {
  const extension = '.' + file.name.split('.').pop()?.toLowerCase();
  if (!accepts[category].split(',').includes(extension)) throw new Error(`${labels[category]}에서 지원하지 않는 파일 형식입니다.`);
  if (!file.size || file.size > 50 * 1024 * 1024) throw new Error('파일은 0바이트 초과, 50MB 이하여야 합니다.');
  if (extension !== '.pdf') return 0;

  let task: ReturnType<typeof getDocument> | undefined;
  let timeoutId: ReturnType<typeof setTimeout> | undefined;
  try {
    task = getDocument({ data: await file.arrayBuffer(), isEvalSupported: false });
    // Password-protected / invalid PDFs are rejected by the backend as well.
    // Do not use a PDF.js failure as proof of corruption: the worker may be
    // unavailable in the embedded preview even for an otherwise valid file.
    task.onPassword = () => { void task?.destroy().catch(() => undefined); };
    // A blocked worker must not freeze the upload queue indefinitely.
    const document = await Promise.race([
      task.promise,
      new Promise<never>((_, reject) => {
        timeoutId = setTimeout(() => reject(new Error('PDF 미리보기 시간 초과')), 7000);
      }),
    ]);
    const pages = document.numPages;
    return Number.isSafeInteger(pages) && pages > 0 ? pages : null;
  } catch {
    return null;
  } finally {
    if (timeoutId !== undefined) clearTimeout(timeoutId);
    // Cleanup is best-effort; a worker shutdown failure must not block upload.
    if (task) {
      try { void task.destroy().catch(() => undefined); } catch { /* backend remains authoritative */ }
    }
  }
}
export function pageUsage(category: Category, saved: number, added: number) {
  const limit = category === 'transcript' ? null : 100;
  const total = saved + added;
  return { saved, added, total, limit, remaining: limit === null ? 0 : Math.max(0, limit - total), over: limit === null ? 0 : Math.max(0, total - limit) };
}
export type UploadTicket = { object_key: string; upload_url: string; transferred?: boolean };
export async function uploadFile(projectId: number, category: Category, file: File, ticket: UploadTicket | undefined, onTicket: (ticket: UploadTicket) => void, onProgress: (percent: number) => void) {
  let current: UploadTicket;
  try {
    current = ticket || await invoke<UploadTicket>(`/projects/${projectId}/upload-url`, 'POST', { category, file_name: file.name });
  } catch (error) {
    throw new Error(`업로드 주소 발급 실패: ${errorMessage(error)}`);
  }
  onTicket(current);
  if (!current.transferred) {
    await new Promise<void>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('PUT', current.upload_url);
      xhr.timeout = 120000;
      xhr.upload.onprogress = e => { if (e.lengthComputable) onProgress(Math.round(e.loaded / e.total * 95)); };
      xhr.onload = () => xhr.status >= 200 && xhr.status < 300 ? resolve() : reject(new Error(`파일 전송 단계에서 실패했습니다 (HTTP ${xhr.status}). 로그인·저장소 연결·네트워크를 확인해 주세요.`));
      xhr.onerror = () => reject(new Error('파일 전송 단계에서 네트워크 또는 저장소 CORS 오류가 발생했습니다.'));
      xhr.ontimeout = () => reject(new Error('전송 시간이 초과했습니다. 다시 시도해 주세요.'));
      xhr.send(file);
    });
    current.transferred = true;
    onTicket(current);
  }
  let record: StudyFile;
  try {
    record = await invoke<StudyFile>(`/projects/${projectId}/files`, 'POST', { category, file_name: file.name, object_key: current.object_key });
  } catch (error) {
    throw new Error(`파일 메타데이터 저장 실패: ${errorMessage(error)}`);
  }
  onProgress(100);
  return record;
}
