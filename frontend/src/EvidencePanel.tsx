import { useEffect, useState } from 'react'
import type { Evidence, Segment } from './api'
import { assetUrl, getEvidence } from './api'
import { LEVEL_INFO, fmtTime } from './levels'

interface Props {
  jobId: string
  segment: Segment | null
  onSeek: (t: number) => void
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
      <aside className="panel evidence empty">
        <h2>근거</h2>
        <p className="muted">타임라인에서 구간을 고르면 이 구간 점수에 기여한 프레임과 영역을 보여 줍니다.</p>
      </aside>
    )
  }

  const info = LEVEL_INFO[segment.level]
  const maxDelta = Math.max(1, ...(ev?.frames ?? []).map((f) => Math.abs(f.delta_score)))
  const hasHeat = (ev?.frames ?? []).some((f) => f.heatmap_asset_id)

  return (
    <aside className="panel evidence">
      <div className="ev-head">
        <div>
          <h2>
            {fmtTime(segment.start_s)} – {fmtTime(segment.end_s)}
          </h2>
          <span className="badge" style={{ background: info.color, color: '#111' }}>
            {info.label}
          </span>
        </div>
        <div className="ev-score" style={{ color: info.color }}>
          {segment.score === null ? '—' : segment.score}
          <small>{segment.score === null ? '분석 불가' : '/ 100'}</small>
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
          {hasHeat && (
            <label className="toggle">
              <input type="checkbox" checked={heat} onChange={(e) => setHeat(e.target.checked)} /> 기여 영역 히트맵 보기
            </label>
          )}
          <ul className="frames">
            {ev.frames.map((f) => (
              <li key={f.image_asset_id}>
                <button className="thumb" onClick={() => onSeek(f.time_s)} title={`${fmtTime(f.time_s)}로 이동`}>
                  <img src={assetUrl(jobId, f.image_asset_id)} alt={`${fmtTime(f.time_s)} 프레임`} />
                  {heat && f.heatmap_asset_id && (
                    <img className="heat" src={assetUrl(jobId, f.heatmap_asset_id)} alt="" aria-hidden />
                  )}
                  <span className="thumb-time">{fmtTime(f.time_s)}</span>
                </button>
                <div className="delta">
                  <div className="delta-label">
                    이 프레임을 빼면 <b>{f.delta_score > 0 ? '−' : '+'}
                    {Math.abs(f.delta_score).toFixed(1)}점</b>
                  </div>
                  <div className="delta-bar">
                    <i
                      style={{
                        width: `${(Math.abs(f.delta_score) / maxDelta) * 100}%`,
                        background: f.delta_score > 0 ? '#d9413f' : '#4a90d9',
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
    </aside>
  )
}
