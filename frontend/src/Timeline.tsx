import { useMemo, useState } from 'react'
import type { Segment } from './api'
import { LEVEL_INFO, fmtTime } from './levels'

interface Props {
  segments: Segment[]
  duration: number
  threshold: number
  currentTime: number
  selectedId: string | null
  onSelect: (seg: Segment) => void
}

const W = 1000 // viewBox 가로 (화면 폭에 맞춰 늘어난다)
const CHART_H = 92
const STRIP_Y = CHART_H + 8
const STRIP_H = 30
const AXIS_H = 18
const H = STRIP_Y + STRIP_H + AXIS_H

export function Timeline({ segments, duration, threshold, currentTime, selectedId, onSelect }: Props) {
  const [hover, setHover] = useState<Segment | null>(null)
  const x = (t: number) => (t / duration) * W
  const y = (score: number) => 6 + (1 - score / 100) * (CHART_H - 12)

  // 점수 꺾은선: null 구간에서 끊는다
  const paths = useMemo(() => {
    const out: string[] = []
    let cur = ''
    for (const s of segments) {
      if (s.raw_score === null) {
        if (cur) out.push(cur)
        cur = ''
        continue
      }
      const px = x((s.start_s + s.end_s) / 2)
      cur += `${cur ? 'L' : 'M'}${px.toFixed(1)},${y(s.raw_score).toFixed(1)}`
    }
    if (cur) out.push(cur)
    return out
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segments, duration])

  const ticks = useMemo(() => {
    const step = duration > 60 ? 10 : duration > 20 ? 5 : duration > 8 ? 2 : 1
    const t: number[] = []
    for (let s = 0; s <= duration + 1e-6; s += step) t.push(s)
    return t
  }, [duration])

  const selIdx = segments.findIndex((s) => s.id === selectedId)
  const onKey = (e: React.KeyboardEvent) => {
    if (!segments.length) return
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault()
      const d = e.key === 'ArrowRight' ? 1 : -1
      const next = segments[Math.max(0, Math.min(segments.length - 1, (selIdx < 0 ? 0 : selIdx + d)))]
      onSelect(next)
    } else if (e.key === 'Enter' && selIdx >= 0) {
      onSelect(segments[selIdx])
    }
  }

  const shown = hover ?? (selIdx >= 0 ? segments[selIdx] : null)

  return (
    <div className="timeline">
      <div className="timeline-head">
        <span className="timeline-title">구간별 AI 생성 의심 점수</span>
        <span className="timeline-readout" aria-live="polite">
          {shown
            ? `${fmtTime(shown.start_s)}–${fmtTime(shown.end_s)} · ${
                shown.score === null ? '분석 불가' : `${shown.score}점 · ${LEVEL_INFO[shown.level].label}`
              }`
            : '구간을 누르면 그 시점으로 이동하고 근거를 보여 줍니다 (←/→ 키로도 이동)'}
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
        onMouseLeave={() => setHover(null)}
      >
        <defs>
          <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill={LEVEL_INFO.unknown.color} />
            <line x1="0" y1="0" x2="0" y2="6" stroke="#2a2d33" strokeWidth="3" />
          </pattern>
        </defs>
        {/* 점수 그래프 배경과 기준선 */}
        <rect x="0" y="0" width={W} height={CHART_H} fill="#161a21" rx="4" />
        {[30, 60].map((v) => (
          <line key={v} x1="0" x2={W} y1={y(v)} y2={y(v)} stroke="#2a3039" strokeDasharray="3 4" />
        ))}
        <line x1="0" x2={W} y1={y(threshold)} y2={y(threshold)} stroke="#d9413f" strokeWidth="1.5" strokeDasharray="6 4" />
        <text x={W - 4} y={y(threshold) - 4} textAnchor="end" className="svg-label red">
          {threshold}점 기준
        </text>
        {paths.map((d, i) => (
          <path key={i} d={d} fill="none" stroke="#e8eaef" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        ))}
        {segments.map((s) =>
          s.raw_score === null ? null : (
            <circle
              key={s.id}
              cx={x((s.start_s + s.end_s) / 2)}
              cy={y(s.raw_score)}
              r={s.id === selectedId ? 4 : 2.2}
              fill={LEVEL_INFO[s.level].color}
            />
          ),
        )}

        {/* 1초 색상 칸 */}
        {segments.map((s) => {
          const sel = s.id === selectedId
          return (
            <g key={s.id} role="option" aria-selected={sel} aria-label={`${fmtTime(s.start_s)} ${s.score ?? '분석 불가'}`}>
              <rect
                x={x(s.start_s) + 0.5}
                y={STRIP_Y}
                width={Math.max(1, x(s.end_s) - x(s.start_s) - 1)}
                height={STRIP_H}
                fill={s.level === 'unknown' ? 'url(#hatch)' : LEVEL_INFO[s.level].color}
                opacity={selectedId && !sel ? 0.72 : 1}
                className="cell"
                onMouseEnter={() => setHover(s)}
                onClick={() => onSelect(s)}
              />
              {/* 칸 위쪽 전체(그래프 영역 포함)도 클릭 가능하게 */}
              <rect
                x={x(s.start_s)}
                y={0}
                width={x(s.end_s) - x(s.start_s)}
                height={CHART_H}
                fill="transparent"
                className="cell"
                onMouseEnter={() => setHover(s)}
                onClick={() => onSelect(s)}
              />
            </g>
          )
        })}
        {selIdx >= 0 && (
          <rect
            x={x(segments[selIdx].start_s)}
            y={STRIP_Y - 3}
            width={x(segments[selIdx].end_s) - x(segments[selIdx].start_s)}
            height={STRIP_H + 6}
            fill="none"
            stroke="#ffffff"
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
            pointerEvents="none"
          />
        )}

        {/* 재생 위치 */}
        <line
          x1={x(currentTime)}
          x2={x(currentTime)}
          y1={0}
          y2={STRIP_Y + STRIP_H + 2}
          stroke="#7cc4ff"
          strokeWidth="2"
          vectorEffect="non-scaling-stroke"
          pointerEvents="none"
        />

        {/* 시간 축 */}
        {ticks.map((t) => (
          <text key={t} x={Math.min(W - 2, Math.max(2, x(t)))} y={H - 3} className="svg-label" textAnchor="middle">
            {t}s
          </text>
        ))}
      </svg>
      <div className="legend">
        {(['low', 'uncertain', 'elevated', 'high', 'unknown'] as const).map((l) => (
          <span key={l} className="legend-item">
            <i style={{ background: LEVEL_INFO[l].color }} />
            {LEVEL_INFO[l].label}
            <small>{{ low: '0–29', uncertain: '30–59', elevated: '60–79', high: '80–100', unknown: '—' }[l]}</small>
          </span>
        ))}
      </div>
    </div>
  )
}
