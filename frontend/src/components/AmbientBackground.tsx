import { useEffect, useRef } from 'react'

/**
 * App-wide animated backdrop (00_full_design_board.png): deep navy, drifting blue/violet light pools,
 * slow diagonal light streaks, a faint perspective floor grid and sparse floating particles.
 * Pure CSS layers + one small canvas (~70 particles). Paused when the tab is hidden; static with reduced motion.
 */
export function AmbientBackground() {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = canvas.current
    if (!c) return
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const ctx = c.getContext('2d')!
    let w = 0, h = 0, raf = 0, last = 0
    const dpr = Math.min(1.5, window.devicePixelRatio || 1)
    const resize = () => { w = c.clientWidth; h = c.clientHeight; c.width = w * dpr; c.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0) }
    resize()
    const rnd = (a: number, b: number) => a + Math.random() * (b - a)
    const P = Array.from({ length: 70 }, () => ({
      x: Math.random(), y: Math.random(), r: rnd(0.6, 1.9), vx: rnd(-0.004, 0.004), vy: rnd(-0.012, -0.003),
      a: rnd(0.15, 0.6), tw: rnd(0, Math.PI * 2), hue: Math.random() < 0.75 ? '120,200,255' : '190,140,255',
    }))
    const draw = (t: number) => {
      const dt = Math.min(0.05, (t - last) / 1000 || 0); last = t
      ctx.clearRect(0, 0, w, h)
      for (const p of P) {
        if (!reduce) {
          p.x += p.vx * dt; p.y += p.vy * dt; p.tw += dt * 1.4
          if (p.y < -0.02) { p.y = 1.02; p.x = Math.random() }
          if (p.x < -0.02) p.x = 1.02; if (p.x > 1.02) p.x = -0.02
        }
        const alpha = p.a * (0.55 + 0.45 * Math.sin(p.tw))
        const g = ctx.createRadialGradient(p.x * w, p.y * h, 0, p.x * w, p.y * h, p.r * 4)
        g.addColorStop(0, `rgba(${p.hue},${alpha})`); g.addColorStop(1, `rgba(${p.hue},0)`)
        ctx.fillStyle = g
        ctx.beginPath(); ctx.arc(p.x * w, p.y * h, p.r * 4, 0, Math.PI * 2); ctx.fill()
      }
      if (!reduce && !document.hidden) raf = requestAnimationFrame(draw)
    }
    const onVis = () => { cancelAnimationFrame(raf); if (!document.hidden) raf = requestAnimationFrame(draw) }
    raf = requestAnimationFrame(draw)
    window.addEventListener('resize', resize)
    document.addEventListener('visibilitychange', onVis)
    return () => { cancelAnimationFrame(raf); window.removeEventListener('resize', resize); document.removeEventListener('visibilitychange', onVis) }
  }, [])

  return (
    <div aria-hidden className="ambient fixed inset-0 -z-10 overflow-hidden pointer-events-none">
      <div className="ambient-pool ambient-pool-a" />
      <div className="ambient-pool ambient-pool-b" />
      <div className="ambient-pool ambient-pool-c" />
      <div className="ambient-streaks" />
      <div className="ambient-grid" />
      <canvas ref={canvas} className="absolute inset-0 w-full h-full" />
      <div className="ambient-vignette" />
    </div>
  )
}
