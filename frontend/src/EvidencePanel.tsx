import { useEffect, useRef, useState } from 'react'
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
  const cacheRef = useRef(new Map<string, Evidence>())
  const [response, setResponse] = useState<{ key: string; evidence: Evidence | null; error: string | null } | null>(null)
  const [heat, setHeat] = useState(true)
  const segmentId = segment?.id
  const evidenceStatus = segment?.evidence_status
  const key = `${jobId}:${segmentId ?? ''}`
  const notComputed = evidenceStatus === 'not_computed'
  const ev: Evidence | null = notComputed && segmentId ? {
    segment_id: segmentId,
    evidence_status: 'unavailable',
    method: 'frame_mask',
    frames: [],
    summary: '이 구간은 점수가 낮아 근거를 계산하지 않았습니다.',
    limitations: [],
  } : cacheRef.current.get(key) ?? (response?.key === key ? response.evidence : null)
  const err = notComputed ? null : response?.key === key ? response.error : null
  const loading = Boolean(segmentId && !ev && !err)

  useEffect(() => {
    if (!segmentId || evidenceStatus === 'not_computed' || cacheRef.current.has(key)) return
    let alive = true
    getEvidence(jobId, segmentId)
      .then((evidence) => {
        cacheRef.current.set(key, evidence)
        if (alive) setResponse({ key, evidence, error: null })
      })
      .catch((error: Error) => {
        if (alive) setResponse({ key, evidence: null, error: error.message })
      })
    return () => { alive = false }
  }, [jobId, segmentId, evidenceStatus, key])

  if (!segment) {
    return (
      <section className="card evidence empty">
        <h2 className="evidence-heading">판단 근거</h2>
        <p className="empty-title">구간을 선택하세요</p>
        <p className="muted">
          타임라인의 칸을 누르면, 그 구간 점수에 기여한 프레임과 영역을 측정한 결과가 여기에 나옵니다.
        </p>
      </section>
    )
  }

  const info = LEVEL_INFO[segment.level]
  const maxDelta = Math.max(1, ...(ev?.frames ?? []).map((f) => Math.abs(f.delta_score)))
  const hasHeat = (ev?.frames ?? []).some((f) => f.heatmap_asset_id)

  return (
    <section className="card evidence">
      <h2 className="evidence-heading">판단 근거</h2>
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

      {ev && ev.evidence_status === 'ready' && (() => {
        const details = ev.details ?? []
        const byGroup = (g: string) => details.filter((d) => d.group === g)
        const legacy = details.filter((d) => !d.group)
        const fused = segment.decided_by === 'fusion'
        const modelScore = segment.model_score != null ? Math.round(segment.model_score) : null
        const list = (ds: typeof details) => ds.length > 0 && (
          <dl className="ev-details">
            {ds.map((d) => (
              <div key={d.title} className="ev-detail">
                <dt>{d.title}</dt>
                <dd>{d.text}</dd>
              </div>
            ))}
          </dl>
        )
        return (<>
          <p className="summary" style={{ marginTop: 14 }}>{ev.summary}</p>
          {byGroup('final').length > 0 && (
            <section className="ev-group">
              <h3>최종 점수</h3>
              {list(byGroup('final'))}
            </section>
          )}
          {(ev.frames.length > 0 || byGroup('model').length > 0) && (
            <section className="ev-group">
              <h3>B5c 모델 판단 근거{modelScore !== null && <span className="ev-group-note"> · B5c {modelScore}점 기준</span>}</h3>
              {fused && (
                <p className="ev-scope">
                  이 묶음의 기여 프레임·히트맵은 B5c 점수({modelScore}점)의 근거입니다. 최종 점수({segment.score}점)는 보조 판단
                  모델이 정했으므로 최종 점수 전체의 근거가 아닙니다.
                </p>
              )}
              {ev.frames.length > 0 && (<>
              <div className="ev-sub">
                <p className="label">B5c 기여 프레임 {ev.frames.length}개</p>
                {hasHeat && (
                  <label className="toggle">
                    <input type="checkbox" checked={heat} onChange={(e) => setHeat(e.target.checked)} /> B5c 히트맵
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
                        <span>빼면 B5c 점수</span>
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
              </>)}
              {list(byGroup('model'))}
            </section>
          )}
          {byGroup('measure').length > 0 && (
            <section className="ev-group">
              <h3>영상 측정 <span className="ev-group-note">· 편집 이상 징후 (모델과 별개)</span></h3>
              {list(byGroup('measure'))}
            </section>
          )}
          {list(legacy)}
          {ev.limitations.length > 0 && (
            <ul className="limitations">
              {ev.limitations.map((l) => (
                <li key={l}>{l}</li>
              ))}
            </ul>
          )}
          <p className="method muted">
            방법: {ev.method === 'frame_mask' ? 'B5c 프레임 마스킹' : ev.method === 'edit_trace' ? '편집 흔적(반복 프레임)' : 'B5c 프레임 마스킹 + 패치 가림'}
            {ev.details?.some((d) => d.title === '편집 흔적') && ev.method !== 'edit_trace' ? ' + 편집 흔적(반복 프레임)' : ''}
            {fused ? ' + 보조 판단 모델(로지스틱 회귀)' : ''}
          </p>
        </>)
      })()}
    </section>
  )
}
