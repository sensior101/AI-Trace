import { useEffect, useRef, useState } from 'react'
import { LEVEL_INFO } from './levels'

const features = [
  { title: '구간별 탐지', body: '영상 전체의 결론보다, 생성 흔적이 나타나는 구간을 찾아봅니다.', icon: 'scan' },
  { title: '정량적 점수', body: '1초 단위의 의심 점수와 시간에 따른 변화를 확인합니다.', icon: 'chart' },
  { title: '판단 근거', body: '점수에 기여한 프레임과 영역을 함께 살펴봅니다.', icon: 'trace' },
]

const useCases = [
  { category: 'NEWS & MEDIA', title: '보도 전, 영상의 맥락을 확인할 때', body: '제보 영상에서 확인이 필요한 구간을 찾고, 해당 시점의 프레임을 살펴봅니다.' },
  { category: 'SOCIAL CONTENT', title: '공유하기 전, 한 번 더 살펴볼 때', body: '짧은 영상 속에 실제 촬영과 생성 장면이 섞여 있는지 구간별로 검토합니다.' },
  { category: 'CONTENT REVIEW', title: '편집된 영상의 출처를 검토할 때', body: '영상 중간에 삽입된 장면을 시간축에서 찾아 원본 맥락과 비교합니다.' },
  { category: 'RESEARCH', title: '모델의 판단을 이해하고 싶을 때', body: '의심 점수뿐 아니라 프레임 제거에 따른 점수 변화와 기여 영역도 확인합니다.' },
]

const technologies = [
  { step: '01', name: 'FFmpeg · PyAV', detail: '영상 정규화 · 프레임 추출', kind: 'VIDEO' },
  { step: '02', name: 'CLIP ViT-B/16', detail: '프레임의 시각적 특징 추출', kind: 'VISION' },
  { step: '03', name: 'Temporal Transformer', detail: '시간 문맥으로 구간별 점수 계산', kind: 'TEMPORAL' },
  { step: '04', name: '프레임 마스킹 · 패치 가림', detail: '기여 프레임 · 영역 시각화', kind: 'EXPLANATION' },
]

const bars = [13, 17, 9, 18, 12, 10, 20, 8, 15, 17, 11, 23, 16, 25, 37, 33, 52, 57, 59, 72, 58, 57, 52, 34, 39, 25, 17, 24, 10, 14, 18, 15, 9, 21, 12, 8, 13, 18, 10, 16, 12, 9, 20, 14, 11, 16, 12, 9]

function FeatureIcon({ type }: { type: string }) {
  return (
    <svg viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      {type === 'scan' ? <path d="M11 5H6a1 1 0 0 0-1 1v5m16-6h5a1 1 0 0 1 1 1v5M5 21v5a1 1 0 0 0 1 1h5m10 0h5a1 1 0 0 0 1-1v-5M10 16h12" /> : type === 'chart' ? <><path d="M5 26v-6m7 6V15m7 11v-9m7 9V9" /><path d="m5 14 7-7 7 4 8-8" /></> : <><path d="M5 17c0-15 22-15 22 0m-18 0c0-10 14-10 14 0 0 6-1 9-3 12M13 28c2-4 2-7 2-11a1 1 0 0 1 2 0c0 5 0 9-2 13M6 21l-1 5m5-9c0 5-1 8-2 11m18-6-1 5" /></>}
    </svg>
  )
}

export function LandingSections() {
  const rootRef = useRef<HTMLDivElement>(null)
  const [activeBar, setActiveBar] = useState<number | null>(null)
  const firstActive = activeBar === null ? -1 : Math.max(0, Math.min(bars.length - 7, activeBar - 3))

  useEffect(() => {
    const root = rootRef.current
    if (!root || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const targets = root.querySelectorAll('.section-eyebrow, h2, .section-intro, .feature-columns article, .use-case-trail, .use-case-trail li, .how-steps li, .landing-signal, .technology-flow article, .technology-stack')
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add('entered')
          observer.unobserve(entry.target)
        }
      }
    }, { threshold: 0.12, rootMargin: '0px 0px -24px 0px' })
    targets.forEach((target) => {
      target.classList.add('scroll-reveal')
      observer.observe(target)
    })
    return () => {
      observer.disconnect()
      targets.forEach((target) => target.classList.remove('scroll-reveal', 'entered'))
    }
  }, [])

  return (
    <div className="landing-sections" ref={rootRef}>
      <section id="about" className="landing-section" aria-labelledby="about-title">
        <p className="section-eyebrow">About</p>
        <h2 id="about-title">진짜와 가짜를 구분하라</h2>
        <p className="section-intro">영상 속 어느 구간에서 AI 생성 흔적이 나타나는지 분석합니다.</p>
        <div className="feature-columns">
          {features.map((feature) => <article key={feature.title}>
            <FeatureIcon type={feature.icon} />
            <h3>{feature.title}</h3>
            <p>{feature.body}</p>
          </article>)}
        </div>
      </section>

      <section id="use-cases" className="landing-section uses-section" aria-labelledby="uses-title">
        <div className="uses-heading">
          <p className="section-eyebrow">Use Cases</p>
          <h2 id="uses-title">영상의 신뢰성 확인이<br />필요한 순간</h2>
        </div>
        <ol className="use-case-trail">
          {useCases.map((item) => <li key={item.category}>
            <span className="trail-star" aria-hidden />
            <span className="use-category">{item.category}</span>
            <h3>{item.title}</h3>
            <p>{item.body}</p>
          </li>)}
        </ol>
      </section>

      <section id="how-it-works" className="landing-section how-section" aria-labelledby="how-title">
        <p className="section-eyebrow">How it Works</p>
        <h2 id="how-title">시간을 따라, 흔적을 찾습니다.</h2>
        <p className="section-intro">업로드한 영상을 1초 단위 구간으로 나누고, 추출한 프레임의 특징과 시간 문맥을 분석합니다.</p>
        <ol className="how-steps">
          <li><span>01</span><h3>영상 업로드</h3><p>MP4 · MOV · WEBM</p></li>
          <li><span>02</span><h3>프레임 추출 · 분석</h3><p>시각적 특징과 시간 문맥</p></li>
          <li><span>03</span><h3>구간별 결과 확인</h3><p>점수 · 타임라인 · 판단 근거</p></li>
        </ol>
        <figure className="landing-signal">
          <div
            className="signal-bars"
            role="slider"
            tabIndex={0}
            aria-label="구간별 점수 시각화 예시 탐색"
            aria-valuemin={0}
            aria-valuemax={bars.length - 1}
            aria-valuenow={activeBar ?? 19}
            aria-valuetext={`${Math.round((activeBar ?? 19) / (bars.length - 1) * 30)}초, 예시 점수 ${Math.round(bars[activeBar ?? 19] / 72 * 100)}점`}
            onPointerMove={(event) => {
              const rect = event.currentTarget.getBoundingClientRect()
              setActiveBar(Math.max(0, Math.min(bars.length - 1, Math.floor((event.clientX - rect.left) / rect.width * bars.length))))
            }}
            onFocus={() => setActiveBar((current) => current ?? 19)}
            onKeyDown={(event) => {
              if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
                event.preventDefault()
                setActiveBar((current) => Math.max(0, Math.min(bars.length - 1, (current ?? 19) + (event.key === 'ArrowRight' ? 1 : -1))))
              }
            }}
          >
            {bars.map((height, index) => {
              const lit = activeBar !== null && index >= firstActive && index < firstActive + 7
              const score = height / 72 * 100
              const color = LEVEL_INFO[score < 30 ? 'low' : score < 60 ? 'uncertain' : score < 80 ? 'elevated' : 'high'].color
              const initialClass = activeBar === null ? index === 19 ? 'signal-peak' : index >= 16 && index <= 22 ? 'signal-elevated' : '' : ''
              return <i key={index} aria-hidden className={initialClass} style={{
                height: `${height / 72 * 100}%`,
                animationDelay: `${index * 0.018}s`,
                backgroundColor: lit ? color : initialClass ? LEVEL_INFO[index === 19 ? 'high' : 'elevated'].color : undefined,
                boxShadow: lit ? `0 0 22px ${color}66` : undefined,
                transform: lit ? `scaleY(${index === activeBar ? 1.14 : 1.06})` : undefined,
              }} />
            })}
          </div>
          <div className="signal-times" aria-hidden><span>00:00</span><span>00:15</span><span>00:30</span></div>
          <figcaption>구간별 점수 시각화 예시</figcaption>
        </figure>
      </section>

      <section id="technology" className="landing-section technology-section" aria-labelledby="technology-title">
        <p className="section-eyebrow">Technology</p>
        <h2 id="technology-title">프레임에서 근거까지</h2>
        <div className="technology-flow">
          {technologies.map((tech) => <article key={tech.step}>
            <div className="tech-node"><span>{tech.step}</span><span className="tech-pins" aria-hidden /></div>
            <span className="use-category">{tech.kind}</span>
            <h3>{tech.name}</h3><p>{tech.detail}</p>
          </article>)}
        </div>
        <div className="technology-stack"><span>PyTorch</span><span>FastAPI</span><span>React</span><span>TypeScript</span><span>Vite</span><span>SQLite</span></div>
      </section>
      <section className="landing-cta" aria-labelledby="try-title">
        <h2 id="try-title">Try it Now</h2>
        <button className="btn primary" onClick={() => window.scrollTo({ top: 0, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })}>Analyze Video</button>
      </section>
      <div id="github" className="landing-github"><a href="https://github.com/sensior101/Synapse" target="_blank" rel="noreferrer">Github ↗ github.com/sensior101/Synapse</a></div>
    </div>
  )
}
