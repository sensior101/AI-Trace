import { useCallback, useEffect, useRef, useState } from 'react'
import type { AnalysisResult, JobStatus, Segment } from './api'
import { ApiError, deleteJob, getEvidence, getResult, getStatus, uploadVideo } from './api'
import { EvidencePanel } from './EvidencePanel'
import { STAGE_LABEL, fmtTime, LEVEL_INFO } from './levels'
import { Timeline } from './Timeline'

type Phase =
  | { kind: 'idle' }
  | { kind: 'uploading'; pct: number; name: string }
  | { kind: 'processing'; jobId: string; status: JobStatus | null; name: string }
  | { kind: 'done'; jobId: string; result: AnalysisResult; name: string }
  | { kind: 'failed'; message: string; name?: string }

const ACCEPT = '.mp4,.mov,.webm,video/mp4,video/quicktime,video/webm'

// 주소에 ?job=<작업 ID> 가 있으면 그 작업 결과를 바로 연다(데모 다시 열기용).
function initialPhase(): Phase {
  const id = new URLSearchParams(window.location.search).get('job')
  return id ? { kind: 'processing', jobId: id, status: null, name: `작업 ${id.slice(0, 8)}` } : { kind: 'idle' }
}

export default function App() {
  const [phase, setPhase] = useState<Phase>(initialPhase)
  const [selected, setSelected] = useState<Segment | null>(null)
  const [time, setTime] = useState(0)
  const [drag, setDrag] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const start = useCallback(async (file: File) => {
    setSelected(null)
    setPhase({ kind: 'uploading', pct: 0, name: file.name })
    try {
      const { job_id } = await uploadVideo(file, (pct) => setPhase({ kind: 'uploading', pct, name: file.name }))
      setPhase({ kind: 'processing', jobId: job_id, status: null, name: file.name })
    } catch (e) {
      setPhase({ kind: 'failed', message: (e as Error).message, name: file.name })
    }
  }, [])

  // 진행 상태 1초 polling
  const processingId = phase.kind === 'processing' ? phase.jobId : null
  const processingName = phase.kind === 'processing' ? phase.name : ''
  useEffect(() => {
    if (!processingId) return
    let alive = true
    let timer = 0
    const tick = async () => {
      try {
        const st = await getStatus(processingId)
        if (!alive) return
        if (st.status === 'failed') {
          setPhase({ kind: 'failed', message: st.error?.message ?? '분석에 실패했습니다.', name: processingName })
        } else if (st.result_ready) {
          const result = await getResult(processingId)
          if (alive) setPhase({ kind: 'done', jobId: processingId, result, name: processingName })
        } else {
          setPhase((p) => (p.kind === 'processing' ? { ...p, status: st } : p))
          timer = window.setTimeout(tick, 1000)
        }
      } catch (e) {
        if (alive) setPhase({ kind: 'failed', message: (e as Error).message, name: processingName })
      }
    }
    timer = window.setTimeout(tick, 300)
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [processingId, processingName])

  // 재생 위치를 부드럽게 따라간다
  const isDone = phase.kind === 'done'
  useEffect(() => {
    if (!isDone) return
    let raf = 0
    const loop = () => {
      const v = videoRef.current
      if (v) setTime(v.currentTime)
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [isDone])

  const seek = (t: number) => {
    const v = videoRef.current
    if (v) v.currentTime = t
  }

  const select = (s: Segment) => {
    setSelected(s)
    seek(s.start_s + 0.001)
  }

  const exportJson = async () => {
    if (phase.kind !== 'done') return
    const { result, jobId } = phase
    const evidence: Record<string, unknown> = {}
    for (const s of result.segments.filter((s) => s.evidence_status === 'ready')) {
      try {
        evidence[s.id] = await getEvidence(jobId, s.id)
      } catch (e) {
        evidence[s.id] = { error: e instanceof ApiError ? e.message : String(e) }
      }
    }
    const blob = new Blob([JSON.stringify({ result, evidence }, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `ai-trace_${phase.name.replace(/\.[^.]+$/, '')}.json`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  const removeResult = async () => {
    if (phase.kind !== 'done') return
    if (!window.confirm('이 영상과 분석 결과를 서버에서 삭제할까요? 되돌릴 수 없습니다.')) return
    try {
      await deleteJob(phase.jobId)
      window.history.replaceState(null, '', window.location.pathname)
      setSelected(null)
      setPhase({ kind: 'idle' })
    } catch (e) {
      window.alert((e as Error).message)
    }
  }

  const onFiles = (files: FileList | null) => {
    const f = files?.[0]
    if (f) start(f)
  }

  const busy = phase.kind === 'uploading' || phase.kind === 'processing'
  const pct = phase.kind === 'uploading' ? phase.pct : phase.kind === 'processing' ? (phase.status?.progress ?? 0) : 0
  const stage =
    phase.kind === 'uploading'
      ? '업로드 중'
      : phase.kind === 'processing'
        ? STAGE_LABEL[phase.status?.stage ?? 'queued']
        : ''

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <span className="logo">AI-TRACE</span>
          <span className="tagline">혼합 영상의 AI 생성 구간 추정</span>
        </div>
        <div className="top-right">
          {phase.kind === 'done' && (
            <span className="filename" title={phase.name}>
              {phase.name}
            </span>
          )}
          <button className="btn" disabled={busy} onClick={() => inputRef.current?.click()}>
            {phase.kind === 'idle' ? '영상 업로드' : '다른 영상 분석'}
          </button>
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            hidden
            onChange={(e) => {
              onFiles(e.target.files)
              e.target.value = ''
            }}
          />
        </div>
      </header>

      {(phase.kind === 'idle' || phase.kind === 'failed') && (
        <main
          className={`drop ${drag ? 'drag' : ''}`}
          onDragOver={(e) => {
            e.preventDefault()
            setDrag(true)
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDrag(false)
            onFiles(e.dataTransfer.files)
          }}
        >
          {phase.kind === 'failed' && (
            <div className="error-box" role="alert">
              <strong>분석하지 못했습니다{phase.name ? ` — ${phase.name}` : ''}</strong>
              <p>{phase.message}</p>
            </div>
          )}
          <div className="drop-inner">
            <p className="drop-title">영상을 끌어다 놓거나 버튼을 눌러 업로드하세요</p>
            <p className="muted">MP4 · MOV · WEBM, 100MB 이하, 2초~2분</p>
            <button className="btn primary" onClick={() => inputRef.current?.click()}>
              {phase.kind === 'failed' ? '다시 업로드' : '영상 선택'}
            </button>
          </div>
        </main>
      )}

      {busy && (
        <main className="progress-view" aria-busy>
          <p className="progress-name">{phase.name}</p>
          <div className="progress-bar" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
            <i style={{ width: `${pct}%` }} />
          </div>
          <p className="progress-stage">
            {stage} · {pct}%
          </p>
        </main>
      )}

      {phase.kind === 'done' && (
        <main className="result">
          <section className="left">
            <div className="player">
              <video ref={videoRef} src={phase.result.video_url} controls preload="auto" />
            </div>
            <Timeline
              segments={phase.result.segments}
              duration={phase.result.duration_s}
              threshold={phase.result.threshold}
              currentTime={time}
              selectedId={selected?.id ?? null}
              onSelect={select}
            />
            <div className="summary-row">
              <span>
                {phase.result.high_ranges.length === 0
                  ? `${phase.result.threshold}점 이상 구간이 없습니다.`
                  : `${phase.result.threshold}점 이상: ` +
                    phase.result.high_ranges.map((r) => `${fmtTime(r.start_s)}–${fmtTime(r.end_s)}`).join(', ')}
              </span>
              <span className="muted">
                모델 {phase.result.model_version} · 지금 {fmtTime(time)}
              </span>
            </div>
            {phase.result.warnings.length > 0 && (
              <ul className="warnings">
                {phase.result.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            )}
          </section>
          <EvidencePanel jobId={phase.jobId} segment={selected} onSeek={seek} />
        </main>
      )}

      <footer className="bottom">
        <span>
          의심 점수는 진위를 증명하지 않으며, 낮은 점수가 실제 촬영을 보장하지 않습니다.{' '}
          <span className="level-key" aria-hidden>
            {(['low', 'uncertain', 'elevated', 'high'] as const).map((l) => (
              <b key={l} style={{ color: LEVEL_INFO[l].color }}>
                ■
              </b>
            ))}
          </span>
        </span>
        {phase.kind === 'done' && (
          <span className="footer-actions">
            <button className="btn ghost" onClick={exportJson}>
              결과 JSON 내보내기
            </button>
            <button className="btn ghost danger" onClick={removeResult}>
              결과 삭제
            </button>
          </span>
        )}
      </footer>
    </div>
  )
}
