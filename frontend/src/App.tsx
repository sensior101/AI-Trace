import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { AnalysisResult, JobStatus, Segment } from './api'
import { ApiError, deleteJob, getEvidence, getResult, getStatus, uploadVideo } from './api'
import { EvidencePanel } from './EvidencePanel'
import { ParticleField } from './ParticleField'
import { LandingSections } from './LandingSections'
import { LEVEL_INFO, STAGES, fmtTime } from './levels'
import { Timeline } from './Timeline'

type Phase =
  | { kind: 'idle' }
  | { kind: 'uploading'; pct: number; name: string }
  | { kind: 'processing'; jobId: string; status: JobStatus | null; name: string; result?: AnalysisResult }
  | { kind: 'done'; jobId: string; result: AnalysisResult; name: string }
  | { kind: 'failed'; message: string; name?: string }

const ACCEPT = '.mp4,.mov,.webm,video/mp4,video/quicktime,video/webm'

// 주소에 ?job=<작업 ID> 가 있으면 그 작업 결과를 바로 연다(데모 다시 열기용).
function initialPhase(): Phase {
  const id = new URLSearchParams(window.location.search).get('job')
  return id ? { kind: 'processing', jobId: id, status: null, name: `작업 ${id.slice(0, 8)}` } : { kind: 'idle' }
}

function Logo() {
  return (
    <svg className="brand-mark" width="44" height="44" viewBox="0 0 64 64" fill="none" aria-hidden>
      <path d="M43 12V9c0-2-2-3-4-2L9 17c-2 1-3 2-3 4v27c0 2 2 3 4 2l3-1" stroke="#eeeef0" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M53 19v-3c0-2-2-3-4-2L19 24c-2 1-3 2-3 4v27c0 2 2 3 4 2l3-1" stroke="#eeeef0" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d="m30 31 27-10c2-1 3 0 3 2v24c0 2-1 3-3 4L30 61c-2 1-3 0-3-2V35c0-2 1-3 3-4Z" stroke="#f0524f" strokeWidth="2.5" strokeLinejoin="round" />
      <path d="m40 35 10 4-10 10Z" fill="#f5f5f7" />
    </svg>
  )
}

export default function App() {
  const [phase, setPhase] = useState<Phase>(initialPhase)
  const [selected, setSelected] = useState<Segment | null>(null)
  const [time, setTime] = useState(0)
  const [drag, setDrag] = useState(false)
  const [revealed, setRevealed] = useState(false)
  const [displayPct, setDisplayPct] = useState(0)
  const displayPctRef = useRef(0)
  const videoRef = useRef<HTMLVideoElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const start = useCallback(async (file: File) => {
    setSelected(null)
    displayPctRef.current = 0
    setDisplayPct(0)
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
          if (alive) setPhase({ kind: 'processing', jobId: processingId, result, status: { ...st, progress: 100, stage: 'done' }, name: processingName })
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

  const progressTarget = phase.kind === 'processing' ? Math.max(0, Math.min(100, Math.round(phase.status?.progress ?? 0))) : 0
  useEffect(() => {
    if (!processingId || progressTarget <= displayPctRef.current) return
    let timer = 0
    const interval = Math.max(4, Math.min(24, 360 / (progressTarget - displayPctRef.current)))
    const count = () => {
      displayPctRef.current = Math.min(progressTarget, displayPctRef.current + 1)
      setDisplayPct(displayPctRef.current)
      if (displayPctRef.current < progressTarget) timer = window.setTimeout(count, interval)
    }
    timer = window.setTimeout(count, interval)
    return () => window.clearTimeout(timer)
  }, [processingId, progressTarget])

  useEffect(() => {
    if (phase.kind !== 'processing' || !phase.result || displayPct < 100) return
    const completed = phase
    const timer = window.setTimeout(() => {
      setPhase({ kind: 'done', jobId: completed.jobId, result: completed.result!, name: completed.name })
    }, 120)
    return () => window.clearTimeout(timer)
  }, [phase, displayPct])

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

  const result = phase.kind === 'done' ? phase.result : null
  const stats = useMemo(() => {
    if (!result) return null
    const scored = result.segments.filter((s) => s.score !== null)
    const highSec = result.high_ranges.reduce((a, r) => a + (r.end_s - r.start_s), 0)
    const peak = scored.reduce<Segment | null>((b, s) => (b === null || (s.score ?? 0) > (b.score ?? 0) ? s : b), null)
    const counts = { low: 0, uncertain: 0, elevated: 0, high: 0, unknown: 0 }
    result.segments.forEach((s) => counts[s.level]++)
    return { highSec, highPct: (highSec / result.duration_s) * 100, peak, counts }
  }, [result])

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
  const stageIdx =
    phase.kind === 'processing' ? phase.result ? STAGES.length : STAGES.findIndex((s) => s.key === phase.status?.stage) : phase.kind === 'uploading' ? -1 : -1

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <Logo />
          <span className="logo">AI<span className="brand-dash">-</span>Trace</span>
        </div>
        {(phase.kind === 'idle' || phase.kind === 'failed') && (
          <nav className="landing-nav" aria-label="페이지 섹션">
            <a href="#about">About</a>
            <a href="#use-cases">Use Cases</a>
            <a href="#how-it-works">How it Works</a>
            <a href="#technology">Technology</a>
            <a href="#github">Github</a>
          </nav>
        )}
        <div className="top-right">
          {phase.kind === 'done' && (
            <span className="filename" title={phase.name}>
              {phase.name}
            </span>
          )}
          {phase.kind !== 'idle' && (
            <button className="btn" disabled={busy} onClick={() => inputRef.current?.click()}>
              다른 영상 분석
            </button>
          )}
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
        <div className="landing-page">
        <main className={`landing ${revealed ? 'revealed' : ''}`}>
          <div className="depth" aria-hidden>
            <div className="floor" />
            <div className="fog" />
          </div>
          <ParticleField startExpanded={revealed} onReveal={() => setRevealed(true)} />
          <div className="vignette" aria-hidden />
          <section className="hero" aria-hidden={!revealed}>
            <h1 className="hero-title">AI-Trace</h1>
            <p className="hero-sub">
              영상 속 <em>AI로 만든 구간</em>을 추적합니다.
            </p>
          </section>
          <section className="dash-wrap" inert={!revealed}>
            <div
              className={`dash ${drag ? 'drag' : ''}`}
              role="button"
              tabIndex={0}
              aria-label="영상 업로드"
              onClick={() => inputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  inputRef.current?.click()
                }
              }}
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
              <div className="dash-bar" aria-hidden>
                <i />
                <i />
                <i />
                <span>AI-Trace · 분석 대시보드</span>
              </div>
              <div className="dash-body">
                {phase.kind === 'failed' && (
                  <div className="error-box" role="alert">
                    <strong>분석하지 못했습니다{phase.name ? ` — ${phase.name}` : ''}</strong>
                    <p>{phase.message}</p>
                  </div>
                )}
                <div className="dash-plus" aria-hidden>
                  <span />
                  <span />
                </div>
                <p className="dash-title">{phase.kind === 'failed' ? '영상을 다시 업로드해주세요.' : '영상을 업로드해주세요.'}</p>
                <p className="dash-hint">클릭하거나 파일을 끌어다 놓으세요</p>
                <p className="dash-spec">MP4 · MOV · WEBM &nbsp;·&nbsp; 100MB 이하 &nbsp;·&nbsp; 2초~2분</p>
              </div>
              <div className="dash-ghost" aria-hidden>
                {Array.from({ length: 24 }, (_, i) => (
                  <i key={i} style={{ animationDelay: `${(i % 8) * 0.18}s` }} />
                ))}
              </div>
            </div>
          </section>
        </main>
        <LandingSections />
        </div>
      )}

      {busy && (
        <main className={`progress-view ${phase.kind === 'uploading' ? 'is-uploading' : ''}`} aria-busy>
          <div className="depth" aria-hidden>
            <div className="floor" />
            <div className="fog" />
          </div>
          <div className="vignette" aria-hidden />
          {phase.kind === 'uploading' && (
            <div className="upload-status" role="status">
              <span className="upload-spinner" aria-hidden />
              <strong>영상을 업로드하고 있습니다</strong>
              <span className="muted">업로드가 끝나면 구간 분석을 시작합니다.</span>
              <span className="sr-only">업로드 {pct}%</span>
            </div>
          )}
          <div className="progress-card" aria-hidden={phase.kind === 'uploading' ? true : undefined}>
            <div className="progress-file"><span className="progress-file-label">파일명</span><span className="progress-name" title={phase.name}>{phase.name}</span></div>
            <div className="progress-head">
              <span>분석 중</span>
              {phase.kind === 'uploading' ? <i className="skeleton skeleton-number" /> : <span className="progress-pct">{displayPct}%</span>}
            </div>
            {phase.kind === 'uploading' ? (
              <div className="skeleton skeleton-track" />
            ) : (
              <div className="progress-bar" role="progressbar" aria-label="분석 진행률" aria-valuenow={displayPct} aria-valuemin={0} aria-valuemax={100}>
                <i style={{ width: `${displayPct}%` }}><span className="progress-wave" aria-hidden /></i>
              </div>
            )}
            <ol className="steps">
              {STAGES.map((s, i) => {
                const state = phase.kind === 'uploading' ? 'todo' : i < stageIdx ? 'done' : i === stageIdx ? 'now' : 'todo'
                return (
                  <li key={s.key} className={state}>
                    <span className="dot" aria-hidden>
                      {state === 'done' ? '✓' : i + 1}
                    </span>
                    <span>
                      <strong>{s.label}</strong>
                      <small>{s.desc}</small>
                    </span>
                  </li>
                )
              })}
            </ol>
          </div>
        </main>
      )}

      {phase.kind === 'done' && stats && (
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
            {phase.result.warnings.length > 0 && (
              <ul className="warnings">
                {phase.result.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            )}
          </section>
          <aside className="right">
            <section className="card summary">
              <div className="summary-top">
                <div>
                  <p className="label">80점 이상 구간</p>
                  <p className="big">
                    {stats.highSec.toFixed(0)}
                    <small>초</small>
                    <span className="of">/ {phase.result.duration_s.toFixed(1)}초 ({stats.highPct.toFixed(0)}%)</span>
                  </p>
                </div>
                {stats.peak && (
                  <button className="peak" onClick={() => select(stats.peak!)} title="최고 점수 구간으로 이동">
                    <span className="label">최고 점수</span>
                    <span className="peak-score" style={{ color: LEVEL_INFO[stats.peak.level].color }}>
                      {stats.peak.score}
                    </span>
                    <span className="muted">{fmtTime(stats.peak.start_s)}</span>
                  </button>
                )}
              </div>
              <div className="dist" aria-label="등급별 구간 비율">
                {(['low', 'uncertain', 'elevated', 'high', 'unknown'] as const).map((l) =>
                  stats.counts[l] ? (
                    <i
                      key={l}
                      style={{ flex: stats.counts[l], background: LEVEL_INFO[l].color }}
                      title={`${LEVEL_INFO[l].label} ${stats.counts[l]}구간`}
                    />
                  ) : null,
                )}
              </div>
              {phase.result.high_ranges.length > 0 ? (
                <div className="chips">
                  {phase.result.high_ranges.map((r) => (
                    <button
                      key={r.start_s}
                      className="chip"
                      onClick={() => {
                        const s = phase.result.segments.find((x) => x.start_s >= r.start_s - 1e-6)
                        if (s) select(s)
                      }}
                    >
                      {fmtTime(r.start_s)}–{fmtTime(r.end_s)}
                    </button>
                  ))}
                </div>
              ) : (
                <p className="muted small">80점 이상 구간이 없습니다.</p>
              )}
              <p className="meta">
                모델 {phase.result.model_version} · 구간 {phase.result.segments.length}개 · 재생 {fmtTime(time)}
              </p>
            </section>
            <EvidencePanel jobId={phase.jobId} segment={selected} onSeek={seek} />
          </aside>
        </main>
      )}

      <footer className="bottom">
        <span>의심 점수는 진위를 증명하지 않으며, 낮은 점수가 실제 촬영을 보장하지 않습니다.</span>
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
