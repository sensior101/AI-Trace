import type { Level } from './api'

export const LEVEL_INFO: Record<Level, { label: string; color: string; text: string }> = {
  low: { label: '낮음', color: '#2f9e5f', text: '#d9f5e4' },
  uncertain: { label: '불확실', color: '#c9a227', text: '#fff4cc' },
  elevated: { label: '주의', color: '#de7b25', text: '#ffe6cf' },
  high: { label: '높음', color: '#d9413f', text: '#ffe0df' },
  unknown: { label: '분석 불가', color: '#5c616b', text: '#e4e6ea' },
}

export const fmtTime = (s: number) => {
  const m = Math.floor(s / 60)
  const sec = s - m * 60
  return `${m}:${sec.toFixed(1).padStart(4, '0')}`
}

export const STAGE_LABEL: Record<string, string> = {
  queued: '대기 중',
  decoding: '영상 읽는 중',
  inference: '구간별 점수 계산 중',
  explaining: '근거 계산 중',
  saving: '결과 저장 중',
  done: '완료',
}
