import { motion, type Variants } from 'motion/react'
import { useEffect, useRef, useState, type ReactNode } from 'react'

/* ---------------------------------------------------------------- motion helpers */
const container: Variants = { hidden: {}, show: { transition: { staggerChildren: 0.06, delayChildren: 0.03 } } }
const child: Variants = { hidden: { opacity: 0, y: 14 }, show: { opacity: 1, y: 0, transition: { duration: 0.42, ease: [0.22, 1, 0.36, 1] } } }
export function Stagger({ children, className = '', style }: { children: ReactNode; className?: string; style?: React.CSSProperties }) {
  return <motion.div variants={container} initial="hidden" animate="show" className={className} style={style}>{children}</motion.div>
}
export function Item({ children, className = '', style }: { children: ReactNode; className?: string; style?: React.CSSProperties }) {
  return <motion.div variants={child} className={className} style={style}>{children}</motion.div>
}

/* ---------------------------------------------------------------- panels */
export function Panel({ title, icon, right, children, className = '', tone, pad = true, style }: {
  title?: ReactNode; icon?: ReactNode; right?: ReactNode; children: ReactNode; className?: string
  tone?: 'cyan' | 'green' | 'violet' | 'amber'; pad?: boolean; style?: React.CSSProperties
}) {
  return (
    <section className={`panel ${tone ? `panel-${tone}` : ''} ${pad ? 'p-3.5' : ''} flex flex-col min-w-0 ${className}`} style={style}>
      {title && (
        <div className="flex items-center gap-2 mb-2.5">
          {icon && <span className="text-cyan">{icon}</span>}
          <h3 className="panel-title">{title}</h3>
          <div className="ml-auto">{right}</div>
        </div>
      )}
      {children}
    </section>
  )
}

export function Chip({ children, tone = 'blue', className = '' }: { children: ReactNode; tone?: 'blue' | 'green' | 'amber' | 'violet' | 'red'; className?: string }) {
  return <span className={`chip chip-${tone} ${className}`}>{children}</span>
}

export function Dot({ color, pulse = false }: { color: string; pulse?: boolean }) {
  return <span className={`inline-block w-2.5 h-2.5 rounded-full ${pulse ? 'pulse-dot' : ''}`} style={{ background: color, boxShadow: `0 0 8px ${color}` }} />
}

/* ---------------------------------------------------------------- animated number (only animates real value changes) */
export function Num({ value, format, className = '' }: { value: number | null | undefined; format: (v: number) => string; className?: string }) {
  const [shown, setShown] = useState<number | null>(value ?? null)
  const from = useRef(value ?? 0)
  useEffect(() => {
    if (value == null) { setShown(null); return }
    const start = from.current, t0 = performance.now(), dur = 450
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches || start === value) { from.current = value; setShown(value); return }
    let raf = 0
    const step = () => {
      const a = Math.min(1, (performance.now() - t0) / dur), e = 1 - Math.pow(1 - a, 3)
      setShown(start + (value - start) * e)
      if (a < 1) raf = requestAnimationFrame(step); else from.current = value
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [value])
  return <span className={className}>{shown == null ? '—' : format(shown)}</span>
}

/* ---------------------------------------------------------------- tabs with sliding indicator */
export function Tabs<T extends string>({ tabs, value, onChange, id }: { tabs: { id: T; label: string }[]; value: T; onChange: (t: T) => void; id: string }) {
  return (
    <div className="flex items-center gap-1">
      {tabs.map(t => (
        <button key={t.id} onClick={() => onChange(t.id)} className={`relative px-4 py-1.5 rounded-full font-display font-semibold text-[14px] transition-colors ${value === t.id ? 'text-cyan' : 'text-slate-300 hover:text-white'}`}>
          {value === t.id && <motion.span layoutId={`tab-${id}`} className="absolute inset-0 rounded-full bg-blue/20 border border-cyan/40 shadow-[0_0_14px_rgba(24,231,255,.25)]" transition={{ type: 'spring', stiffness: 400, damping: 32 }} />}
          <span className="relative">{t.label}</span>
          {value === t.id && <motion.span layoutId={`tab-line-${id}`} className="absolute left-3 right-3 -bottom-[3px] h-[2px] rounded bg-cyan shadow-[0_0_8px_#18e7ff]" />}
        </button>
      ))}
    </div>
  )
}

/* ---------------------------------------------------------------- misc */
export function Empty({ children }: { children: ReactNode }) {
  return <div className="text-[13px] text-slate-400 py-8 text-center">{children}</div>
}

/** "2s ago" from the backend's HH:MM:SS event clock (same machine as the browser in this deployment). */
export function ago(hms: string, now = new Date()) {
  const [h, m, s] = hms.split(':').map(Number)
  if ([h, m, s].some(Number.isNaN)) return hms
  const t = new Date(now); t.setHours(h, m, s, 0)
  let d = Math.round((now.getTime() - t.getTime()) / 1000)
  if (d < 0) d += 86400
  return d < 60 ? `${d}s ago` : d < 3600 ? `${Math.floor(d / 60)}m ago` : hms
}
