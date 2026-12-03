import { useMemo, useRef, useState } from 'react'
import type { Segment } from './api'
import { LEVEL_INFO, fmtTime } from './levels'

interface Props {
  segments: Segment[]
  duration: number
  threshold: number
  currentTime: number
  selectedId: string | null
  onSelect: (seg: Segment, time?: number) => void
  traces?: { start_s: number; end_s: number }[]
}

const W = 1000 // viewBox 가로 (화면 폭에 맞춰 늘어난다)
const CHART_H = 96
const STRIP_Y = CHART_H + 10
const STRIP_H = 64
const AXIS_H = 20
const H = STRIP_Y + STRIP_H + AXIS_H

export function Timeline({ segments, duration, threshold, currentTime, selectedId, onSelect, traces = [] }: Props) {
  const [hover, setHover] = useState<Segment | null>(null)
  const [hoverX, setHoverX] = useState(0)
  const wrapRef = useRef<HTMLDivElement>(null)
  const x = (t: number) => (t / duration) * W
  const y = (score: number) => 8 + (1 - score / 100) * (CHART_H - 14)

  // 점수 꺾은선과 아래 채움: null 구간에서 끊는다
  const lines = useMemo(() => {
    const out: { d: string; area: string }[] = []
    let pts: [number, number][] = []
    const flush = () => {
      if (pts.length) {
        const d = pts.map(([px, py], i) => `${i ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`).join('')
        const area = `${d}L${pts[pts.length - 1][0].toFixed(1)},${CHART_H}L${pts[0][0].toFixed(1)},${CHART_H}Z`
        out.push({ d, area })
      }
      pts = []
    }
    for (const s of segments) {
      if (s.raw_score === null) {
        flush()
        continue
      }
      if (!pts.length && s.start_s <= 1e-6) pts.push([0, y(0)])
      pts.push([x((s.start_s + s.end_s) / 2), y(s.raw_score)])
      if (s.end_s >= duration - 1e-6) pts.push([W, y(0)])
    }
    flush()
    return out
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segments, duration])

  // 임계값 이상 연속 구간(괄호 표시용)
  const highRuns = useMemo(() => {
    const runs: [number, number][] = []
    for (const s of segments) {
      if (s.score !== null && s.score >= threshold) {
        const last = runs[runs.length - 1]
        if (last && Math.abs(last[1] - s.start_s) < 1e-6) last[1] = s.end_s
        else runs.push([s.start_s, s.end_s])
      }
    }
    return runs
  }, [segments, threshold])

  const ticks = useMemo(() => {
    const step = duration > 60 ? 10 : duration > 20 ? 5 : duration > 8 ? 2 : 1
    const t: number[] = []
    for (let s = 0; s <= duration + 1e-6; s += step) t.push(s)
    return t
  }, [duration])

  const barWidth = (segment: Segment) => Math.max(1, x(segment.end_s) - x(segment.start_s) - Math.min(7, W / segments.length * 0.22))
  const barHeight = (segment: Segment) => segment.score === null ? 10 : 8 + segment.score / 100 * (STRIP_H - 8)
  const selIdx = segments.findIndex((s) => s.id === selectedId)
  const onKey = (e: React.KeyboardEvent) => {
    if (!segments.length) return
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault()
      const d = e.key === 'ArrowRight' ? 1 : -1
      onSelect(segments[Math.max(0, Math.min(segments.length - 1, selIdx < 0 ? 0 : selIdx + d))])
    } else if (e.key === 'Enter' && selIdx >= 0) {
      onSelect(segments[selIdx])
    }
  }

  const enter = (s: Segment, e: React.MouseEvent) => {
    setHover(s)
    const r = wrapRef.current?.getBoundingClientRect()
    if (r) setHoverX(e.clientX - r.left)
  }

  const scrub = (event: React.PointerEvent<SVGSVGElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    const at = Math.max(0, Math.min(duration, (event.clientX - bounds.left) / bounds.width * duration))
    const segment = segments.find((item) => at >= item.start_s && at < item.end_s) ?? segments[segments.length - 1]
    if (segment) onSelect(segment, at)
  }

  const shown = hover ?? (selIdx >= 0 ? segments[selIdx] : null)

  return (
    <div className="timeline" ref={wrapRef}>
      <div className="timeline-head">
        <div>
          <span className="timeline-title">구간별 AI 생성 의심 점수</span>
          <span className="timeline-hint">구간을 선택하여 자세한 분석 결과를 확인하세요.</span>
        </div>
        <span className="timeline-readout" aria-live="polite">
          {shown ? (
            <>
              <b style={{ color: LEVEL_INFO[shown.level].color }}>
                {shown.score === null ? '분석 불가' : `${shown.score}점 · ${LEVEL_INFO[shown.level].label}`}
              </b>
              <span>
                {fmtTime(shown.start_s)}–{fmtTime(shown.end_s)}
              </span>
            </>
          ) : (
            <span className="muted">구간을 선택하세요</span>
          )}
        </span>
      </div>
      <svg
        className="timeline-svg"
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        role="listbox"
        aria-label="구간별 점수 타임라인"
        tabIndex={0}
        onKeyDown={onKey}
        onPointerDown={(event) => {
          if (event.button !== 0) return
          event.preventDefault()
          event.currentTarget.focus()
          event.currentTarget.setPointerCapture(event.pointerId)
          scrub(event)
        }}
        onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) scrub(event) }}
        onPointerUp={(event) => {
          if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
        }}
        onMouseLeave={() => setHover(null)}
      >
        <defs>
          <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill={LEVEL_INFO.unknown.color} />
            <line x1="0" y1="0" x2="0" y2="6" stroke="#2a2f38" strokeWidth="3" />
          </pattern>
          <linearGradient id="area" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={LEVEL_INFO.high.color} stopOpacity="0.28" />
            <stop offset="100%" stopColor={LEVEL_INFO.high.color} stopOpacity="0" />
          </linearGradient>
        </defs>

        {/* 임계값 이상 구간 배경 */}
        {highRuns.map(([a, b]) => (
          <rect key={a} x={x(a)} y={0} width={x(b) - x(a)} height={CHART_H} fill="rgba(240,82,79,.07)" />
        ))}
        {/* 편집 흔적(반복 프레임) 구간 */}
        {traces.map((r) => (
          <g key={`tr${r.start_s}`} pointerEvents="none">
            <rect x={x(r.start_s)} y={0} width={x(Math.min(r.end_s, duration)) - x(r.start_s)} height={CHART_H} fill="rgba(167,139,250,.13)" />
            <rect x={x(r.start_s)} y={0} width={x(Math.min(r.end_s, duration)) - x(r.start_s)} height={4} fill="#a78bfa" />
          </g>
        ))}
        {[30, 60].map((v) => (
          <line key={v} x1="0" x2={W} y1={y(v)} y2={y(v)} stroke="#262e3b" strokeDasharray="2 5" vectorEffect="non-scaling-stroke" />
        ))}
        <line
          x1="0"
          x2={W}
          y1={y(threshold)}
          y2={y(threshold)}
          stroke={LEVEL_INFO.high.color}
          strokeWidth="1.2"
          strokeDasharray="6 4"
          vectorEffect="non-scaling-stroke"
        />
        {lines.map((l, i) => (
          <g key={i}>
            <path d={l.area} fill="url(#area)" />
            <path d={l.d} fill="none" stroke="#e9edf4" strokeWidth="1.8" vectorEffect="non-scaling-stroke" />
          </g>
        ))}

        {/* 1초 색상 칸 */}
        {segments.map((s) => {
          const sel = s.id === selectedId
          return (
            <g key={s.id} role="option" aria-selected={sel} aria-label={`${fmtTime(s.start_s)} ${s.score ?? '분석 불가'}`}>
              <rect
                x={x(s.start_s) + 0.6}
                y={STRIP_Y + STRIP_H - barHeight(s)}
                width={barWidth(s)}
                height={barHeight(s)}
                rx={3}
                fill={s.level === 'unknown' ? 'url(#hatch)' : LEVEL_INFO[s.level].color}
                opacity={selectedId && !sel ? 0.82 : 1}
                className="cell"
                onMouseMove={(e) => enter(s, e)}
              />
              <rect
                x={x(s.start_s)}
                y={0}
                width={x(s.end_s) - x(s.start_s)}
                height={STRIP_Y + STRIP_H}
                fill="transparent"
                className="cell"
                onMouseMove={(e) => enter(s, e)}
              />
            </g>
          )
        })}
        {selIdx >= 0 && (
          <rect
            x={x(segments[selIdx].start_s) + 0.6}
            y={STRIP_Y + STRIP_H - barHeight(segments[selIdx])}
            width={barWidth(segments[selIdx])}
            height={barHeight(segments[selIdx])}
            fill="none"
            stroke="#ffffff"
            strokeWidth="2"
            rx={3}
            vectorEffect="non-scaling-stroke"
            pointerEvents="none"
          />
        )}

        {/* 재생 위치 */}
        <line
          className="playhead"
          x1={x(currentTime)}
          x2={x(currentTime)}
          y1={0}
          y2={STRIP_Y + STRIP_H + 3}
          stroke="#7cc4ff"
          strokeWidth="2"
          vectorEffect="non-scaling-stroke"
          pointerEvents="none"
        />

        {/* 시간 축 */}
        {ticks.map((t) => (
          <text key={t} x={Math.min(W - 2, Math.max(2, x(t)))} y={H - 4} className="svg-label" textAnchor="middle">
            {t}s
          </text>
        ))}
      </svg>
      {hover && (
        <div
          className="tl-tip"
          style={{ left: Math.min(Math.max(hoverX, 70), (wrapRef.current?.clientWidth ?? 600) - 70) }}
          aria-hidden
        >
          <b style={{ color: LEVEL_INFO[hover.level].color }}>{hover.score === null ? '—' : hover.score}</b>
          <span>{LEVEL_INFO[hover.level].label}</span>
          <small>
            {fmtTime(hover.start_s)}–{fmtTime(hover.end_s)}
          </small>
        </div>
      )}
      <div className="legend">
        {(['low', 'uncertain', 'elevated', 'high', 'unknown'] as const).map((l) => (
          <span key={l} className="legend-item">
            <i style={{ background: LEVEL_INFO[l].color }} />
            {LEVEL_INFO[l].label}
            <small>{LEVEL_INFO[l].range}</small>
          </span>
        ))}
        {traces.length > 0 && (
          <span className="legend-item">
            <i style={{ background: '#a78bfa' }} />
            편집 흔적
          </span>
        )}
        <span className="legend-item">
          <i className="threshold-key" style={{ borderColor: LEVEL_INFO.high.color }} />
          {threshold}점 기준
        </span>
      </div>
    </div>
  )
}
