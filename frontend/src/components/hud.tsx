import { AnimatePresence, motion } from 'motion/react'
import { Box, Layers, Network, Workflow } from 'lucide-react'
import type { ReactNode } from 'react'
import { variantOf, type Layout, type RobotView, type SimEvent, type Snapshot } from '../api/client'
import { ROBOT_COLORS, useSim } from '../stores/sim'
import { Dot, Num } from './ui'

/* ================================================================ KPI card (01_dashboard_overview) */
export function KpiCard({ label, value, sub, icon, tone, color }: { label: string; value: ReactNode; sub?: ReactNode; icon: ReactNode; tone?: 'cyan' | 'green' | 'violet'; color: string }) {
  return (
    <div className={`panel ${tone ? `panel-${tone}` : ''} px-4 py-3.5 flex items-center gap-3.5 min-w-0`}>
      <div className="w-14 h-14 shrink-0 rounded-full grid place-items-center" style={{ background: `radial-gradient(circle, ${color}40, ${color}12 70%)`, border: `1.5px solid ${color}aa`, boxShadow: `0 0 18px ${color}55`, color }}>{icon}</div>
      <div className="min-w-0">
        <div className="text-[14px] text-slate-200 font-display font-semibold truncate">{label}</div>
        <div className="font-display font-extrabold text-[30px] leading-[1.05] text-white">{value}</div>
        {sub && <div className="text-[12px] truncate" style={{ color: `${color}` }}>{sub}</div>}
      </div>
    </div>
  )
}

/* ================================================================ speech bubble */
export function SpeechBubble({ text, className = '', tail = 'bottom-left' }: { text: string; className?: string; tail?: 'bottom-left' | 'left' }) {
  return (
    <div className={`relative ${className}`}>
      <AnimatePresence mode="wait">
        <motion.div key={text} initial={{ opacity: 0, scale: 0.92, y: 6 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.96 }}
          transition={{ duration: 0.25 }}
          className="rounded-2xl px-5 py-3.5 font-display text-[17px] leading-snug text-white border border-cyan/60 bg-[rgba(8,16,40,.85)] shadow-[0_0_24px_rgba(24,231,255,.3),inset_0_0_18px_rgba(24,231,255,.08)]">
          {text}
        </motion.div>
      </AnimatePresence>
      <div className={`absolute w-4 h-4 rotate-45 bg-[rgb(8,16,40)] border-cyan/60 ${tail === 'left' ? '-left-2 top-8 border-l border-b' : 'left-10 -bottom-2 border-r border-b'}`} />
    </div>
  )
}

/* ================================================================ robot status phrase — built only from backend fields */
export function statusPhrase(r: RobotView): { text: string; color: string } {
  if (r.status === 'crashed') return { text: 'Crashed', color: '#ff4d70' }
  if (r.status === 'depleted') return { text: 'Battery depleted', color: '#ffb648' }
  if (r.status === 'finished') return { text: 'All deliveries done', color: '#28e8a1' }
  if (r.status === 'timeout') return { text: 'Timed out', color: '#9560ff' }
  if (r.anim === 'charging') return { text: `Charging${r.target ? ` · ${r.target.name}` : ''}`, color: '#28e8a1' }
  if (r.anim === 'picking_up') return { text: 'Picking up', color: '#18e7ff' }
  if (r.anim === 'delivering') return { text: 'Delivered', color: '#28e8a1' }
  const dest = r.target ? ` → ${r.target.name}` : ''
  if (r.carrying) return { text: `Delivering${dest}`, color: '#18e7ff' }
  if (r.target?.name.startsWith('C')) return { text: `To charger${dest}`, color: '#28e8a1' }
  return { text: `${r.anim === 'waiting' ? 'Waiting' : 'Heading to pickup'}${dest}`, color: '#7fb4ff' }
}

/* ================================================================ 2D warehouse map (no WebGL) */
const hex = (cx: number, cy: number, r: number) => Array.from({ length: 6 }, (_, i) => { const a = Math.PI / 6 + (i * Math.PI) / 3; return `${cx + r * Math.cos(a)},${cy + r * Math.sin(a)}` }).join(' ')

function RobotGlyph({ r, c, tickMs, label, selected }: { r: RobotView; c: number; tickMs: number; label: boolean; selected: boolean }) {
  const col = (ROBOT_COLORS[r.id] ?? ROBOT_COLORS.robot_1).main
  const dead = r.status === 'crashed' || r.status === 'depleted'
  const s = c / 50
  return (
    <g style={{ transform: `translate(${r.x * c + c / 2}px, ${r.y * c + c / 2}px)`, transition: `transform ${tickMs}ms ease-in-out` }}>
      <circle r={c * 0.46} fill={col} opacity={selected ? 0.28 : 0.16} filter="url(#glow)" />
      <g transform={`scale(${s})`} opacity={dead ? 0.55 : 1}>
        <line x1={0} y1={-22} x2={0} y2={-15} stroke={col} strokeWidth={2} />
        <circle cx={0} cy={-23} r={2.6} fill={col} />
        <rect x={-15} y={-15} width={30} height={24} rx={8} fill="#e9eef8" stroke={col} strokeWidth={2.2} />
        <rect x={-11} y={-11} width={22} height={13} rx={5} fill="#0a1430" />
        <circle cx={-5} cy={-4.5} r={2.6} fill={dead ? '#ff4d70' : col} />
        <circle cx={5} cy={-4.5} r={2.6} fill={dead ? '#ff4d70' : col} />
        <rect x={-12} y={10} width={24} height={6} rx={3} fill={col} opacity={0.85} />
        {r.carrying && <rect x={-8} y={-33} width={16} height={11} rx={1.5} fill="#c99a5e" stroke="#8a6a3c" />}
      </g>
      {label && (
        <g transform={`translate(0, ${c * 0.47})`}>
          <rect x={-c * 0.36} y={0} width={c * 0.72} height={c * 0.3} rx={4} fill={col} opacity={0.9} />
          <text y={c * 0.22} textAnchor="middle" fontSize={c * 0.21} fontWeight={800} fill="#04112a" fontFamily="Exo 2">{(ROBOT_COLORS[r.id] ?? ROBOT_COLORS.robot_1).short}</text>
        </g>
      )}
    </g>
  )
}

export function GridMap({ layout, snapshot, trails = {}, variant = 'full', tickMs = 250, selected }: {
  layout: Layout; snapshot: Snapshot | null; trails?: Record<string, number[][]>; variant?: 'full' | 'mini'; tickMs?: number; selected?: string
}) {
  const full = variant === 'full'
  const size = 640, c = size / 16
  const chargers = snapshot?.chargers ?? layout.chargers.map(ch => ({ ...ch, online: true }))
  const waiting: Record<string, number> = {}
  snapshot?.packages.forEach(p => { if (p.state === 'waiting' || p.state === 'queued' || p.state === 'pending') waiting[p.pickup] = (waiting[p.pickup] ?? 0) + 1 })
  const badge = (x: number, y: number, label: string, color: string, key: string) => (
    <g key={key}>
      <polygon points={hex(x * c + c / 2, y * c + c / 2, c * 0.4)} fill="#071433" stroke={color} strokeWidth={full ? 2.5 : 3} filter="url(#glow)" />
      {full && <text x={x * c + c / 2} y={y * c + c / 2 + 6} textAnchor="middle" fontSize={17} fontWeight={800} fill={color} fontFamily="Exo 2">{label}</text>}
    </g>
  )
  return (
    <svg viewBox={`-4 -4 ${size + 8} ${size + 8}`} className="w-full h-full" preserveAspectRatio="xMidYMid meet" role="img" aria-label="2D warehouse map">
      <defs>
        <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="3" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
        <linearGradient id="crate" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#e8752a" /><stop offset="1" stopColor="#b9501a" /></linearGradient>
        <pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="#3a0d1c" /><line x1="0" y1="0" x2="0" y2="8" stroke="#ff4d70" strokeWidth="3" /></pattern>
      </defs>
      <rect x={-4} y={-4} width={size + 8} height={size + 8} rx={10} fill="#060d22" stroke="#2a4a90" strokeWidth={1.5} />
      {Array.from({ length: 17 }).map((_, i) => (
        <g key={i} stroke="#1a2c58" strokeWidth={1}><line x1={i * c} y1={0} x2={i * c} y2={size} /><line x1={0} y1={i * c} x2={size} y2={i * c} /></g>
      ))}
      {layout.shelves.map(([x, y], i) => (
        <g key={`s${x}-${y}`} transform={`translate(${x * c + 3}, ${y * c + 3})`}>
          <rect width={c - 6} height={c - 6} rx={3} fill="url(#crate)" stroke="#ff8a3a" strokeOpacity={0.55} />
          {full && <>
            <rect x={5} y={6} width={15 + (i % 3) * 2} height={13} rx={1.5} fill="#f2c38a" opacity={0.55} />
            <rect x={23} y={21} width={16} height={15 - (i % 2) * 3} rx={1.5} fill="#f6d3a2" opacity={0.45} />
            <line x1={0} y1={(c - 6) / 2} x2={c - 6} y2={(c - 6) / 2} stroke="#7a2c08" strokeOpacity={0.6} />
          </>}
        </g>
      ))}
      {snapshot?.blocked.map(([x, y]) => <rect key={`b${x}-${y}`} x={x * c + 2} y={y * c + 2} width={c - 4} height={c - 4} rx={3} fill="url(#hatch)" opacity={0.85} />)}
      {/* confirmed movement history from backend snapshots */}
      {snapshot?.robots.map(r => {
        const col = (ROBOT_COLORS[r.id] ?? ROBOT_COLORS.robot_1).main
        const t = trails[r.id] ?? []
        return (
          <g key={`t${r.id}`}>
            {t.length > 1 && <polyline points={t.map(([x, y]) => `${x * c + c / 2},${y * c + c / 2}`).join(' ')} fill="none" stroke={col} strokeWidth={full ? 4 : 5} strokeLinejoin="round" strokeLinecap="round" opacity={0.85} filter="url(#glow)" />}
            {r.target && r.status === 'active' && <circle cx={r.target.x * c + c / 2} cy={r.target.y * c + c / 2} r={c * 0.47} fill="none" stroke={col} strokeWidth={2} strokeDasharray="4 3" />}
          </g>
        )
      })}
      {layout.pickups.map(p => badge(p.x, p.y, p.id, '#18e7ff', p.id))}
      {layout.deliveries.map(d => badge(d.x, d.y, d.id, '#ffd23f', d.id))}
      {chargers.map(ch => badge(ch.x, ch.y, ch.id, ch.online ? '#28e8a1' : '#ff4d70', ch.id))}
      {full && layout.pickups.map(p => waiting[p.id] ? (
        <g key={`w${p.id}`} transform={`translate(${p.x * c + c - 14}, ${p.y * c + 2})`}>
          <rect width={14} height={12} rx={2} fill="#c99a5e" stroke="#7a5a30" /><text x={7} y={10} fontSize={9} textAnchor="middle" fontWeight={800} fill="#2a1a06">{waiting[p.id]}</text>
        </g>) : null)}
      {snapshot?.obstacles.map(o => (
        <g key={o.id}>
          {(o.next_x !== o.x || o.next_y !== o.y) && <rect x={o.next_x * c + 4} y={o.next_y * c + 4} width={c - 8} height={c - 8} rx={4} fill="none" stroke="#ff4d70" strokeWidth={1.5} strokeDasharray="4 3" />}
          <g style={{ transform: `translate(${o.x * c + c / 2}px, ${o.y * c + c / 2}px)`, transition: `transform ${tickMs}ms ease-in-out` }}>
            <rect x={-15} y={-12} width={30} height={24} rx={5} fill="#f2a900" stroke="#ffd36b" />
            <rect x={-9} y={-7} width={10} height={14} rx={2} fill="#1b1f29" />
            {full && <text x={9} y={5} fontSize={12} textAnchor="middle" fontWeight={900} fill="#1b1f29">!</text>}
          </g>
        </g>
      ))}
      {snapshot?.robots.map(r => <RobotGlyph key={r.id} r={r} c={c} tickMs={tickMs} label={full} selected={selected === r.id} />)}
    </svg>
  )
}

/* ================================================================ event list */
export const EVENT_COLOR: Record<string, string> = {
  package_delivered: '#28e8a1', package_picked_up: '#18e7ff', collision: '#ff4d70', battery_depleted: '#ff4d70', battery_warning: '#ffb648',
  deadline_missed: '#ffb648', aisle_blocked: '#ff4d70', charger_outage: '#ffb648', event_cleared: '#28e8a1', episode_start: '#9560ff',
  episode_end: '#9560ff', difficulty_changed: '#ee4ddb', reset: '#7b8bb5',
}
export const evKey = (e: SimEvent) => `${e.time}|${e.type}|${e.robot_id ?? ''}|${e.message}`

export function EventList({ events, limit = 30, compact = false }: { events: SimEvent[]; limit?: number; compact?: boolean }) {
  if (!events.length) return <div className="text-slate-500 text-[13px] text-center py-6">No events yet — start the simulation.</div>
  return (
    <div className="flex flex-col gap-1.5">
      {events.slice(0, limit).map(e => {
        const rc = e.robot_id ? ROBOT_COLORS[e.robot_id] : null
        return (
          <div key={evKey(e)} className={`flash-in flex gap-2.5 items-start rounded-lg ${compact ? 'px-2 py-1' : 'px-2.5 py-1.5'} bg-white/[.03]`}>
            <span className="mt-[5px]"><Dot color={EVENT_COLOR[e.type] ?? '#7b8bb5'} /></span>
            <div className="min-w-0 leading-snug">
              <div className={compact ? 'text-[12.5px]' : 'text-[13.5px]'}>
                {rc && <b style={{ color: rc.main }}>{rc.short} </b>}
                <span className="text-slate-100">{e.message.replace(/^Robot \d+\s*/i, '').replace(/\brobot_(\d+)/gi, 'Robot #$1')}</span>
              </div>
              <div className="text-[11.5px] text-slate-400 font-mono">{e.time}</div>
            </div>
          </div>
        )
      })}
    </div>
  )
}

/* ================================================================ bonus / extension tiles (04_omni_voice_assistant) */
export function BonusTiles() {
  const { extensions, config, configure, agents } = useSim()
  // Availability comes from the backend registry for the CURRENT policy and robot count.
  // The policy is never switched automatically: if the selected variant cannot learn online, the tile is disabled.
  const n = config?.num_robots ?? 2
  const cv = variantOf(agents.find(agent => agent.id === config?.agent), n)
  const onlineOk = !!cv?.available && !!cv?.online_learning_supported
  const hrl = variantOf(agents.find(agent => agent.id === 'hierarchical_smdp'), n)
  const hrlAny = agents.find(agent => agent.id === 'hierarchical_smdp')?.supported_robot_counts ?? []
  const enableOnline = () => { configure({ online_learning: !config?.online_learning }) }
  const tiles: { k: string; t: string; icon: ReactNode; c: string; state: string; stateColor: string; onClick?: () => void; title: string }[] = [
    { k: 'multi_agent', t: 'Multi-Agent', icon: <Network size={30} />, c: '#28e8a1', state: 'PARTIAL', stateColor: '#ffb648', title: extensions.multi_agent?.note ?? '2 robots, shared policy' },
    { k: 'online_learning', t: 'Online RL', icon: <Box size={30} />, c: '#18e7ff', state: config?.online_learning ? 'ON' : onlineOk ? 'OFF' : 'UNAVAILABLE', stateColor: config?.online_learning ? '#18e7ff' : onlineOk ? '#7b8bb5' : '#ffb648',
      onClick: config?.online_learning || onlineOk ? enableOnline : undefined,
      title: onlineOk || config?.online_learning ? 'Updates go to an isolated online child; the frozen checkpoint is never modified. Pause before changing modes.' : `Selected variant cannot learn online: ${cv?.reason ?? 'not supported'}` },
    { k: 'adaptive_environment', t: 'Adaptive Env', icon: <Layers size={30} />, c: '#ffb648', state: config?.adaptive_difficulty ? 'PARTIAL · ON' : 'PARTIAL · OFF', stateColor: config?.adaptive_difficulty ? '#28e8a1' : '#7b8bb5',
      onClick: () => configure({ adaptive_difficulty: !config?.adaptive_difficulty }), title: 'Live episode-boundary adaptation is available; controlled paired experiments and validated hysteresis evidence are not complete.' },
    { k: 'hierarchical_rl', t: 'Hierarchical RL', icon: <Workflow size={30} />, c: '#c45cff',
      state: config?.agent === 'hierarchical_smdp' ? 'ACTIVE' : hrl?.available ? 'AVAILABLE' : hrlAny.length ? (hrlAny[0] === 1 ? 'SOLO ONLY' : 'PAIRED ONLY') : 'NO CHECKPOINT',
      stateColor: config?.agent === 'hierarchical_smdp' ? '#28e8a1' : hrl?.available ? '#c45cff' : '#7b8bb5',
      title: hrl?.available ? `Options/SMDP checkpoint ${hrl.checkpoint_id ?? ''} available for ${n} robot(s); select it in Settings.` : hrl?.reason ?? 'Not reported by the API' },
  ]
  return (
    <div className="grid grid-cols-4 gap-3">
      {tiles.map(t => (
        <button key={t.k} onClick={t.onClick} disabled={!t.onClick} title={t.title}
          className={`panel py-4 px-2 flex flex-col items-center gap-1.5 transition-transform ${t.onClick ? 'hover:-translate-y-0.5 cursor-pointer' : 'cursor-default'}`}
          style={{ borderColor: `${t.c}66` }}>
          <span style={{ color: t.c, filter: `drop-shadow(0 0 8px ${t.c})` }}>{t.icon}</span>
          <span className="font-display font-bold text-[16px] text-white">{t.t}</span>
          <span className="font-display font-extrabold text-[14px] tracking-wide" style={{ color: t.stateColor }}>{t.state}</span>
        </button>
      ))}
    </div>
  )
}

/* ================================================================ battery bar */
export function BatteryBar({ pct }: { pct: number | null }) {
  const v = pct ?? 0
  const c = v > 50 ? '#28e8a1' : v > 25 ? '#ffb648' : '#ff4d70'
  return (
    <div>
      <div className="font-display font-semibold text-[15px]">Battery: <Num value={pct} format={x => `${x.toFixed(0)}%`} /></div>
      <div className="h-2.5 rounded-full bg-white/10 mt-1.5 overflow-hidden">
        <motion.div className="h-full rounded-full" animate={{ width: `${v}%` }} transition={{ duration: 0.4 }} style={{ background: `linear-gradient(90deg, ${c}aa, ${c})`, boxShadow: `0 0 10px ${c}` }} />
      </div>
    </div>
  )
}
