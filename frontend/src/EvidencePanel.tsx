import { useEffect, useState } from 'react'
import type { Evidence, Segment } from './api'
import { assetUrl, getEvidence } from './api'
import { LEVEL_INFO, fmtTime } from './levels'

interface Props {
  jobId: string
  segment: Segment | null
  onSeek: (t: number) => void
}

function ScoreRing({ score, color }: { score: number | null; color: string }) {
  const r = 30
  const c = 2 * Math.PI * r
  const v = score ?? 0
  return (
    <svg width="76" height="76" viewBox="0 0 76 76" className="ring" aria-hidden>
      <circle cx="38" cy="38" r={r} fill="none" stroke="#232a36" strokeWidth="7" />
      <circle
        cx="38"
        cy="38"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="7"
        strokeLinecap="round"
        strokeDasharray={`${(v / 100) * c} ${c}`}
        transform="rotate(-90 38 38)"
      />
      <text x="38" y="44" textAnchor="middle" className="ring-num" fill={color}>
        {score === null ? '—' : score}
      </text>
    </svg>
  )
}

export function EvidencePanel({ jobId, segment, onSeek }: Props) {
  const [ev, setEv] = useState<Evidence | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [heat, setHeat] = useState(true)

  useEffect(() => {
    setEv(null)
    setErr(null)
    if (!segment) return
    let alive = true
    setLoading(true)
    getEvidence(jobId, segment.id)
      .then((e) => alive && setEv(e))
      .catch((e: Error) => alive && setErr(e.message))
      .finally(() => alive && setLoading(false))
    return () => {
      alive = false
    }
  }, [jobId, segment])

  if (!segment) {
    return (
      <section className="card evidence empty">
        <p className="label">근거</p>
        <p className="empty-title">구간을 선택하세요</p>
        <p className="muted">
          타임라인의 칸이나 위의 빨간 구간을 누르면, 그 구간 점수에 기여한 프레임과 영역을 측정한 결과가 여기에 나옵니다.
        </p>
      </section>
    )
  }

  const info = LEVEL_INFO[segment.level]
  const maxDelta = Math.max(1, ...(ev?.frames ?? []).map((f) => Math.abs(f.delta_score)))
  const hasHeat = (ev?.frames ?? []).some((f) => f.heatmap_asset_id)

  return (
    <section className="card evidence">
      <div className="ev-head">
        <ScoreRing score={segment.score} color={info.color} />
        <div className="ev-title">
          <p className="label">선택한 구간</p>
          <h2>
            {fmtTime(segment.start_s)} – {fmtTime(segment.end_s)}
          </h2>
          <span className="badge" style={{ background: info.soft, color: info.color, borderColor: info.color }}>
            {info.label} {segment.score !== null && `· ${segment.score}점`}
          </span>
        </div>
      </div>

      {loading && <p className="muted">근거를 불러오는 중…</p>}
      {err && <p className="error-text">{err}</p>}

      {ev && ev.evidence_status === 'unavailable' && (
        <div className="notice">
          <strong>근거 없음</strong>
          <p>{ev.summary}</p>
        </div>
      )}

      {ev && ev.evidence_status === 'ready' && (
        <>
          <p className="summary">{ev.summary}</p>
          <div className="ev-sub">
            <p className="label">기여 프레임 {ev.frames.length}개</p>
            {hasHeat && (
              <label className="toggle">
                <input type="checkbox" checked={heat} onChange={(e) => setHeat(e.target.checked)} /> 히트맵
              </label>
            )}
          </div>
          <ul className="frames">
            {ev.frames.map((f, i) => (
              <li key={f.image_asset_id}>
                <button className="thumb" onClick={() => onSeek(f.time_s)} title={`${fmtTime(f.time_s)}로 이동`}>
                  <img src={assetUrl(jobId, f.image_asset_id)} alt={`${fmtTime(f.time_s)} 프레임`} />
                  {heat && f.heatmap_asset_id && (
                    <img className="heat" src={assetUrl(jobId, f.heatmap_asset_id)} alt="" aria-hidden />
                  )}
                  <span className="thumb-rank">#{i + 1}</span>
                  <span className="thumb-time">{fmtTime(f.time_s)}</span>
                </button>
                <div className="delta">
                  <div className="delta-label">
                    <span>이 프레임을 빼면</span>
                    {Math.abs(f.delta_score) < 0.05 ? (
                      <b className="flat">변화 없음</b>
                    ) : (
                      <b className={f.delta_score > 0 ? 'down' : 'up'}>
                        {f.delta_score > 0 ? '−' : '+'}
                        {Math.abs(f.delta_score).toFixed(1)}점
                      </b>
                    )}
                  </div>
                  <div className="delta-bar">
                    <i
                      style={{
                        width: `${(Math.abs(f.delta_score) / maxDelta) * 100}%`,
                        background: f.delta_score > 0 ? '#f0524f' : '#4a90d9',
                      }}
                    />
                  </div>
                </div>
              </li>
            ))}
          </ul>
          {ev.limitations.length > 0 && (
            <ul className="limitations">
              {ev.limitations.map((l) => (
                <li key={l}>{l}</li>
              ))}
            </ul>
          )}
          <p className="method muted">방법: {ev.method === 'frame_mask' ? '프레임 마스킹' : '프레임 마스킹 + 패치 가림'}</p>
        </>
      )}
    </section>
  )
}
