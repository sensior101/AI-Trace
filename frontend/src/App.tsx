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
      <path className="brand-layer brand-layer-back" d="M43 12V9c0-2-2-3-4-2L9 17c-2 1-3 2-3 4v27c0 2 2 3 4 2l3-1" stroke="#eeeef0" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      <path className="brand-layer brand-layer-middle" d="M53 19v-3c0-2-2-3-4-2L19 24c-2 1-3 2-3 4v27c0 2 2 3 4 2l3-1" stroke="#eeeef0" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      <g className="brand-layer brand-layer-front">
      <path d="m30 31 27-10c2-1 3 0 3 2v24c0 2-1 3-3 4L30 61c-2 1-3 0-3-2V35c0-2 1-3 3-4Z" stroke="#f0524f" strokeWidth="2.5" strokeLinejoin="round" />
      <path d="m40 35 10 4-10 10Z" fill="#f5f5f7" />
      </g>
    </svg>
  )
}

function CountUp({ value, decimals = 0, format }: { value: number; decimals?: number; format?: 'time' | 'count' }) {
  const [shown, setShown] = useState(0)
  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setShown(value)
      return
    }
    const started = performance.now()
    let frameId = 0
    const update = (now: number) => {
      const progress = Math.min(1, (now - started) / 750)
      setShown(value * (1 - Math.pow(1 - progress, 3)))
      if (progress < 1) frameId = requestAnimationFrame(update)
    }
    frameId = requestAnimationFrame(update)
    return () => cancelAnimationFrame(frameId)
  }, [value])
  const formatValue = (amount: number) => format === 'time' ? fmtTime(amount).padStart(7, '0') : format === 'count' ? amount.toFixed(0).padStart(2, '0') : amount.toFixed(decimals)
  return <span aria-label={formatValue(value)}>{formatValue(shown)}</span>
}

export default function App() {
  const [phase, setPhase] = useState<Phase>(initialPhase)
  const [selected, setSelected] = useState<Segment | null>(null)
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [muted, setMuted] = useState(false)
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

  const isDone = phase.kind === 'done'
  useEffect(() => {
    if (!isDone) return
    const video = videoRef.current
    if (!video) return
    let raf = 0
    const sync = () => setTime(video.currentTime)
    const fallback = () => {
      sync()
      raf = requestAnimationFrame(fallback)
    }
    const events = ['loadedmetadata', 'seeking', 'seeked', 'timeupdate', 'ratechange', 'pause', 'ended']
    events.forEach((event) => video.addEventListener(event, sync))
    sync()
    raf = requestAnimationFrame(fallback)
    return () => {
      cancelAnimationFrame(raf)
      events.forEach((event) => video.removeEventListener(event, sync))
    }
  }, [isDone])

  const seek = (t: number) => {
    const video = videoRef.current
    if (!video) return
    video.currentTime = Math.max(0, Math.min(video.duration || t, t))
    setTime(video.currentTime)
  }

  const select = (s: Segment, at = s.start_s + 0.001) => {
    setSelected(s)
    seek(at)
  }

  const togglePlayback = () => {
    const video = videoRef.current
    if (!video) return
    if (video.paused) void video.play().catch(() => setPlaying(false))
    else video.pause()
  }

  const result = phase.kind === 'done' ? phase.result : null
  const playbackSegment = playing && result
    ? result.segments.find((segment) => time >= segment.start_s && time < segment.end_s)
      ?? (time >= result.duration_s ? result.segments[result.segments.length - 1] : null)
    : null
  const activeSegment = playbackSegment ?? selected
  useEffect(() => {
    if (playbackSegment) setSelected(playbackSegment)
  }, [playbackSegment])

  const stats = useMemo(() => {
    if (!result) return null
    const scored = result.segments.filter((s) => s.score !== null)
    const highSec = result.high_ranges.reduce((a, r) => a + (r.end_s - r.start_s), 0)
    const peak = scored.reduce<Segment | null>((b, s) => (b === null || (s.score ?? 0) > (b.score ?? 0) ? s : b), null)
    return { highSec, peak }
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
        <a className="brand" href="/" aria-label="AI-Trace 홈으로">
          <Logo />
          <span className="logo"><span>AI</span><span className="brand-dash">-</span><span>Trace</span></span>
        </a>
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
              영상 속 <em>AI 생성 흔적</em>을 추적합니다.
            </p>
            <p className="hero-description">
              시각적·시간적 특징을 분석하여 의심 구간과 판단 근거를 제공합니다.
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
                  <i key={i} style={{ animationDelay: `${(i % 8) * 0.18}s`, background: LEVEL_INFO[i < 5 || i >= 20 ? 'low' : i < 8 ? 'uncertain' : i < 16 ? 'high' : 'elevated'].color }} />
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
          <section className="result-stats" aria-label="분석 요약">
            <article className="stat-board stat-primary">
              <p>최고 AI 생성 의심 점수</p>
              <strong style={{ color: stats.peak ? LEVEL_INFO[stats.peak.level].color : LEVEL_INFO.unknown.color }}>
                {stats.peak ? <CountUp value={stats.peak.score ?? 0} /> : '—'}<small> / 100</small>
              </strong>
              <span className="stat-level" style={{ color: stats.peak ? LEVEL_INFO[stats.peak.level].color : LEVEL_INFO.unknown.color }}>{LEVEL_INFO[stats.peak?.level ?? 'unknown'].label}</span>
            </article>
            <article className="stat-board">
              <p>영상 길이</p><strong><CountUp value={phase.result.duration_s} decimals={1} format="time" /></strong>
            </article>
            <article className="stat-board">
              <p>높음 구간</p><strong><CountUp value={stats.highSec} decimals={1} /><small>s</small></strong>
            </article>
            <article className={`stat-board${phase.result.edit_traces?.ranges.length ? ' stat-trace' : ''}`}>
              <p>편집 흔적</p>
              {phase.result.edit_traces?.ranges.length ? (
                <>
                  <strong>{phase.result.edit_traces.ranges.map((r) => `${r.start_s.toFixed(0)}~${r.end_s.toFixed(0)}초`).join(', ')}</strong>
                  <span className="stat-level">다른 영상을 이어 붙인 흔적</span>
                </>
              ) : phase.result.edit_traces?.whole_video_converted ? (
                <>
                  <strong>전체</strong>
                  <span className="stat-level">영상 전체 fps 변환</span>
                </>
              ) : (
                <strong>{phase.result.edit_traces ? '없음' : '—'}</strong>
              )}
            </article>
          </section>
          <section className="card media-board">
            <div className="player">
              <video ref={videoRef} src={phase.result.video_url} playsInline preload="auto"
                onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)}
                onVolumeChange={() => setMuted(videoRef.current?.muted ?? false)} onClick={togglePlayback} />
            </div>
            <div className="playback-controls">
              <button className="playback-button" onClick={togglePlayback} aria-label={playing ? '일시정지' : '재생'}>
                <svg viewBox="0 0 24 24" aria-hidden>{playing ? <path d="M7 5h4v14H7zm6 0h4v14h-4z" /> : <path d="m8 5 11 7-11 7z" />}</svg>
              </button>
              <span className="playback-time">{fmtTime(time)} / {fmtTime(phase.result.duration_s)}</span>
              <button className="playback-button playback-mute" aria-label={muted ? '음소거 해제' : '음소거'} aria-pressed={muted} onClick={() => { if (videoRef.current) videoRef.current.muted = !videoRef.current.muted }}>
                <svg viewBox="0 0 24 24" aria-hidden><path d="M4 9h4l5-4v14l-5-4H4z" />{muted ? <path d="m17 9 5 6m0-6-5 6" fill="none" stroke="currentColor" strokeWidth="2" /> : <path d="M16 8q6 4 0 8m3-11q9 7 0 14" fill="none" stroke="currentColor" strokeWidth="1.5" />}</svg>
              </button>
              <button className="playback-button" aria-label="전체화면" onClick={() => {
                const board = videoRef.current?.closest('.media-board')
                if (document.fullscreenElement) void document.exitFullscreen()
                else if (board) void board.requestFullscreen()
              }}>
                <svg viewBox="0 0 24 24" fill="none" aria-hidden><path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5" fill="none" stroke="currentColor" strokeWidth="2" /></svg>
              </button>
            </div>
            <Timeline
              segments={phase.result.segments}
              duration={phase.result.duration_s}
              threshold={phase.result.threshold}
              currentTime={time}
              selectedId={activeSegment?.id ?? null}
              onSelect={select}
              traces={phase.result.edit_traces?.ranges ?? []}
            />
            {phase.result.warnings.length > 0 && <ul className="warnings">{phase.result.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>}
          </section>
          <aside className="right">
            <EvidencePanel jobId={phase.jobId} segment={activeSegment} onSeek={seek} />
            <button className="btn result-another" onClick={() => inputRef.current?.click()}>다른 영상 분석</button>
          </aside>
        </main>
      )}

      <footer className="bottom">
        <span>점수는 AI 생성 가능성에 대한 추정치이며, 최종 판단의 근거로 단독 사용할 수 없습니다.</span>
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
