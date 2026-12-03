import type { Level } from './api'

// 점수 구간과 색의 의미는 고정: 0–29 낮음 / 30–59 불확실 / 60–79 주의 / 80–100 높음 / 분석 불가
export const LEVEL_INFO: Record<Level, { label: string; color: string; soft: string; range: string }> = {
  low: { label: '낮음', color: '#529b7a', soft: 'rgba(82,155,122,.14)', range: '0–29' },
  uncertain: { label: '불확실', color: '#b5a269', soft: 'rgba(181,162,105,.14)', range: '30–59' },
  elevated: { label: '주의', color: '#cb896a', soft: 'rgba(203,137,106,.14)', range: '60–79' },
  high: { label: '높음', color: '#e06869', soft: 'rgba(224,104,105,.16)', range: '80–100' },
  unknown: { label: '분석 불가', color: '#5f6673', soft: 'rgba(95,102,115,.18)', range: '—' },
}

export const fmtTime = (s: number) => {
  const m = Math.floor(s / 60)
  const sec = s - m * 60
  return `${m}:${sec.toFixed(1).padStart(4, '0')}`
}

export const STAGES = [
  { key: 'decoding', label: '영상 읽기', desc: '8fps로 맞추고 프레임 추출' },
  { key: 'inference', label: '구간별 점수', desc: 'CLIP 특징 + 시간 모델로 1초마다 판정' },
  { key: 'explaining', label: '근거 계산', desc: '점수에 기여한 프레임·영역 측정' },
  { key: 'saving', label: '결과 정리', desc: '타임라인과 근거 저장' },
] as const

export const STAGE_LABEL: Record<string, string> = {
  queued: '대기 중',
  decoding: '영상 읽는 중',
  inference: '구간별 점수 계산 중',
  explaining: '근거 계산 중',
  saving: '결과 저장 중',
  done: '완료',
}
