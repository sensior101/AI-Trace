// contracts/*.schema.json 과 같은 모양의 타입과 API 호출.

export type Level = 'low' | 'uncertain' | 'elevated' | 'high' | 'unknown'
export type EvidenceStatus = 'ready' | 'unavailable' | 'not_computed'

export interface Segment {
  id: string
  start_s: number
  end_s: number
  score: number | null
  raw_score: number | null
  model_score?: number | null
  decided_by?: 'model' | 'fusion'
  level: Level
  evidence_status: EvidenceStatus
}

export interface AnalysisResult {
  schema_version: string
  job_id: string
  status: 'completed' | 'partial'
  model_version: string
  duration_s: number
  sample_fps: number
  threshold: number
  temperature: number
  video_url: string
  segments: Segment[]
  high_ranges: { start_s: number; end_s: number }[]
  warnings: string[]
  edit_traces?: EditTraces | null
}

export interface EditTraces {
  native_fps: number
  ranges: { start_s: number; end_s: number; dups_per_s: number; outside_per_s: number }[]
  whole_video_converted: boolean
  whole_dups_per_s: number | null
}

export interface EvidenceFrame {
  time_s: number
  delta_score: number
  image_asset_id: string
  heatmap_asset_id: string | null
}

export interface Evidence {
  segment_id: string
  evidence_status: 'ready' | 'unavailable'
  method: string
  frames: EvidenceFrame[]
  summary: string
  details?: { group?: 'final' | 'model' | 'measure'; title: string; text: string }[]
  limitations: string[]
}

export interface ApiErrorBody {
  code: string
  message: string
  retryable: boolean
}

export interface JobStatus {
  job_id: string
  status: 'queued' | 'running' | 'completed' | 'partial' | 'failed'
  stage: 'queued' | 'decoding' | 'inference' | 'explaining' | 'saving' | 'done'
  progress: number
  error: ApiErrorBody | null
  result_ready: boolean
}

export class ApiError extends Error {
  readonly code: string
  readonly retryable: boolean
  constructor(body: ApiErrorBody) {
    super(body.message)
    this.code = body.code
    this.retryable = body.retryable
  }
}

const BASE = '/api/v1'

async function json<T>(res: Response): Promise<T> {
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    throw new ApiError(body?.error ?? { code: 'INTERNAL', message: '서버와 통신하지 못했습니다.', retryable: true })
  }
  return body as T
}

export function uploadVideo(file: File, onProgress: (pct: number) => void): Promise<{ job_id: string }> {
  // fetch는 업로드 진행률을 주지 않으므로 XHR을 쓴다.
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${BASE}/jobs`)
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100))
    xhr.onload = () => {
      let body: unknown = null
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        /* 비어 있는 응답 */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as { job_id: string })
      else
        reject(
          new ApiError(
            (body as { error?: ApiErrorBody } | null)?.error ?? {
              code: 'INTERNAL',
              message: '업로드에 실패했습니다.',
              retryable: true,
            },
          ),
        )
    }
    xhr.onerror = () => reject(new ApiError({ code: 'INTERNAL', message: '서버에 연결하지 못했습니다.', retryable: true }))
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

export const getStatus = (id: string) => fetch(`${BASE}/jobs/${id}`).then((r) => json<JobStatus>(r))
export const getResult = (id: string) => fetch(`${BASE}/jobs/${id}/result`).then((r) => json<AnalysisResult>(r))
export const getEvidence = (id: string, sid: string) =>
  fetch(`${BASE}/jobs/${id}/segments/${sid}/evidence`).then((r) => json<Evidence>(r))
export const assetUrl = (id: string, assetId: string) => `${BASE}/jobs/${id}/assets/${assetId}`

export async function deleteJob(id: string): Promise<void> {
  const res = await fetch(`${BASE}/jobs/${id}`, { method: 'DELETE' })
  if (!res.ok) await json<unknown>(res)
}
