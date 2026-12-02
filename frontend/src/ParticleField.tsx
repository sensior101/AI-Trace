import { useEffect, useRef, useState } from 'react'

/** 빛이 모여 회전하는 구를 만들고, 클릭하면 곡선으로 펼쳐진다. */
const N = 1500
const DUST = 260
const T_GATHER = 1.6
const T_MORPH = 2.0
const SPIN = 0.45 // rad/s
const FOCAL = 900 // 원근 초점 거리(px)

type P = {
  sx: number; sy: number; sz: number // 시작 위치(구 반지름 배수)
  dx: number; dy: number; dz: number // 구 위의 단위 방향
  rad: number // 구 반지름 배수(겉껍질 위주, 안쪽도 조금)
  u: number // 곡선 위 위치 0~1 (경도 순서)
  tubeA: number; tubeR: number // 곡선 단면 위 각도·반지름 배수
  delay: number; size: number; bright: number
  ph: [number, number, number]; fr: [number, number, number]
}

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2)
const clamp01 = (t: number) => Math.max(0, Math.min(1, t))

function makeParticles(): P[] {
  const golden = Math.PI * (3 - Math.sqrt(5))
  const ps: P[] = []
  for (let i = 0; i < N; i++) {
    // 피보나치 구: 고르게 퍼진 방향
    const y = 1 - (i / (N - 1)) * 2
    const r = Math.sqrt(1 - y * y)
    const th = golden * i
    const dx = Math.cos(th) * r, dz = Math.sin(th) * r
    const lon = (Math.atan2(dz, dx) + Math.PI) / (Math.PI * 2) // 경도 0~1
    const shell = Math.random() < 0.82 ? 0.9 + Math.random() * 0.12 : Math.cbrt(Math.random()) * 0.9 // 겉껍질 82%, 속 18%
    ps.push({
      sx: (Math.random() - 0.5) * 7, sy: (Math.random() - 0.5) * 5, sz: (Math.random() - 0.5) * 6 + 1.5,
      dx, dy: y, dz, rad: shell,
      u: lon, tubeA: Math.random() * Math.PI * 2, tubeR: Math.sqrt(Math.random()),
      delay: Math.random() * 0.5, size: 0.6 + Math.random() * 1.5, bright: 0.45 + Math.random() * 0.55,
      ph: [Math.random() * 6.3, Math.random() * 6.3, Math.random() * 6.3],
      fr: [0.4 + Math.random() * 0.8, 0.35 + Math.random() * 0.8, 0.3 + Math.random() * 0.7],
    })
  }
  return ps
}

export function ParticleField({ onReveal, startExpanded = false }: { onReveal?: () => void; startExpanded?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const requestedRef = useRef(startExpanded)
  const hoverRef = useRef({ active: false, x: 0, y: 0 })
  const [opened, setOpened] = useState(startExpanded)
  const revealRef = useRef(onReveal)
  revealRef.current = onReveal

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const ps = makeParticles()
    const dust = Array.from({ length: DUST }, () => ({
      x: (Math.random() - 0.5) * 4000, y: (Math.random() - 0.5) * 2400, z: Math.random() * 3600 + 400,
      s: 0.4 + Math.random() * 0.9,
    }))
    const px = new Float32Array(N), py = new Float32Array(N), pz = new Float32Array(N)
    const order = Array.from({ length: N }, (_, i) => i)

    let w = 0, h = 0, raf = 0, revealed = false
    const resize = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1)
      const r = canvas.getBoundingClientRect()
      w = r.width
      h = r.height
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(canvas)

    const t0 = performance.now()
    let last = t0
    let hoverStrength = 0
    let morphStart = reduce || startExpanded ? 0 : Infinity

    const frame = (now: number) => {
      const t = reduce || startExpanded ? 60 + (reduce ? 0 : (now - t0) / 1000) : (now - t0) / 1000
      const dt = Math.min(0.05, (now - last) / 1000)
      last = now
      const hoverTarget = hoverRef.current.active && !requestedRef.current && !reduce ? 1 : 0
      hoverStrength += (hoverTarget - hoverStrength) * (1 - Math.exp(-dt * 7))
      if (requestedRef.current && !Number.isFinite(morphStart)) morphStart = Math.max(t, T_GATHER + 0.5)
      if (!revealed && t >= morphStart) {
        revealed = true
        revealRef.current?.()
      }
      const cx = w / 2, cy = h * 0.5
      const R = Math.min(w, h) * 0.24 // 구 반지름(px)
      const amp = Math.min(h * 0.2, 150)
      const tube = Math.max(10, R * 0.09)
      const edge = w / 2 + 64
      const halfLen = edge * (FOCAL * 1.1 + amp + tube + 12)
        / Math.max(FOCAL * 0.1, FOCAL * Math.cos(0.22) - edge * Math.sin(0.22))

      ctx.clearRect(0, 0, w, h)

      // ── 배경 먼지: 멀리서 천천히 다가오는 깊이층
      for (const d of dust) {
        if (!reduce) d.z -= 60 * dt
        if (d.z < 200) {
          d.z = 4000
          d.x = (Math.random() - 0.5) * 4000
          d.y = (Math.random() - 0.5) * 2400
        }
        const k = FOCAL / d.z
        const x = cx + d.x * k, y = cy + d.y * k
        if (x < -10 || x > w + 10 || y < -10 || y > h + 10) continue
        const a = Math.min(0.55, 0.12 + (1 - d.z / 4000) * 0.5)
        ctx.fillStyle = `rgba(150, 170, 210, ${a})`
        ctx.fillRect(x, y, d.s * k * 2.2 + 0.4, d.s * k * 2.2 + 0.4)
      }

      // ── 회전: 구 단계에서는 자전, 곡선 단계에서는 살짝 흔들림
      const spinAng = Number.isFinite(morphStart)
        ? Math.atan2(Math.sin(SPIN * morphStart), Math.cos(SPIN * morphStart)) + SPIN * Math.max(0, t - morphStart)
        : SPIN * t
      const m = ease(clamp01((t - morphStart) / T_MORPH))
      const sway = Math.sin(t * 0.35) * 0.22 * m
      const pitch = 0.38 * (1 - m) + 0.18 * m
      const cyaw = Math.cos(spinAng * (1 - m) + sway), syaw = Math.sin(spinAng * (1 - m) + sway)
      const cp = Math.cos(pitch), sp = Math.sin(pitch)
      const fl = m // 둥둥 효과

      for (let i = 0; i < N; i++) {
        const p = ps[i]
        // 구 위 자리(모델 좌표, px)
        const sxp = p.dx * R * p.rad, syp = p.dy * R * p.rad, szp = p.dz * R * p.rad
        // 곡선 위 자리(모델 좌표, px): x축을 따라 한 주기 사인(S), z로 살짝 감아 3D 튜브
        const ph = p.u * Math.PI * 2
        const cxp = -halfLen + p.u * 2 * halfLen
        const cyp = -amp * Math.sin(ph)
        const czp = amp * 0.55 * Math.cos(ph)
        const tr = tube * p.tubeR
        const kxp = cxp, kyp = cyp + Math.cos(p.tubeA) * tr, kzp = czp + Math.sin(p.tubeA) * tr
        // 시작 자리(흩어짐)
        const g = ease(clamp01((t - p.delay) / (T_GATHER - 0.15)))
        let x = p.sx * R * (1 - g) + sxp * g
        let y = p.sy * R * (1 - g) + syp * g
        let z = p.sz * R * (1 - g) + szp * g
        x += (kxp - x) * m
        y += (kyp - y) * m
        z += (kzp - z) * m
        x += Math.sin(t * p.fr[0] + p.ph[0]) * 6 * fl
        y += Math.sin(t * p.fr[1] + p.ph[1]) * 6 * fl
        z += Math.sin(t * p.fr[2] + p.ph[2]) * 6 * fl
        // 회전(yaw → pitch)
        const x1 = x * cyaw + z * syaw
        const z1 = -x * syaw + z * cyaw
        const y2 = y * cp - z1 * sp
        const z2 = y * sp + z1 * cp
        const hover = hoverRef.current
        const projection = FOCAL / Math.max(50, z2 + FOCAL * 1.1)
        const distance = Math.hypot(x1 * projection - hover.x, y2 * projection - hover.y)
        const reach = R * 0.84
        const local = clamp01(1 - distance / reach)
        const falloff = local * local * (3 - 2 * local)
        const front = clamp01(-z2 / (R * 0.2))
        const ripple = Math.sin(distance / reach * Math.PI * 3 - t * 8)
          * 0.1575 * falloff * front * hoverStrength * g * (1 - m)
        const scale = 1 + ripple
        px[i] = x1 * scale
        py[i] = y2 * scale
        pz[i] = z2 * scale
      }

      // 먼 것부터 그린다
      order.sort((a, b) => pz[b] - pz[a])
      ctx.globalCompositeOperation = 'lighter'
      for (const i of order) {
        const p = ps[i]
        const zc = pz[i] + FOCAL * 1.1
        if (zc < 50) continue
        const k = FOCAL / zc
        const x = cx + px[i] * k, y = cy + py[i] * k
        const depth = clamp01((pz[i] + R) / (2 * R)) // 0 = 가까움, 1 = 멂
        const g = ease(clamp01((t - p.delay) / (T_GATHER - 0.15)))
        const a = p.bright * (0.3 + 0.7 * g) * (1 - depth * 0.6)
        const s = p.size * k * (1.25 - depth * 0.45)
        ctx.fillStyle = `rgba(240, 72, 70, ${a * 0.16})`
        ctx.beginPath()
        ctx.arc(x, y, s * 3, 0, Math.PI * 2)
        ctx.fill()
        ctx.fillStyle = `rgba(255, ${110 + Math.round((1 - depth) * 60)}, ${100 + Math.round((1 - depth) * 50)}, ${a})`
        ctx.beginPath()
        ctx.arc(x, y, s, 0, Math.PI * 2)
        ctx.fill()
      }
      ctx.globalCompositeOperation = 'source-over'
      if (!reduce) raf = requestAnimationFrame(frame)
    }
    raf = requestAnimationFrame(frame)
    return () => {
      cancelAnimationFrame(raf)
      ro.disconnect()
    }
  }, [])

  return (
    <>
      <canvas ref={ref} className="particles" aria-hidden />
      {!opened && (
        <button
          className="orb-trigger"
          aria-label="구를 눌러 분석 대시보드 열기"
          onPointerEnter={(event) => {
            if (event.pointerType !== 'touch') hoverRef.current.active = true
          }}
          onPointerMove={(event) => {
            if (event.pointerType === 'touch') return
            const bounds = ref.current?.getBoundingClientRect()
            if (!bounds) return
            hoverRef.current = {
              active: true,
              x: event.clientX - bounds.left - bounds.width / 2,
              y: event.clientY - bounds.top - bounds.height / 2,
            }
          }}
          onPointerLeave={() => { hoverRef.current.active = false }}
          onPointerCancel={() => { hoverRef.current.active = false }}
          onClick={() => {
            hoverRef.current.active = false
            requestedRef.current = true
            setOpened(true)
          }}
        >
        </button>
      )}
    </>
  )
}
