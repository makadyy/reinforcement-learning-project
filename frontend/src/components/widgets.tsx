import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { BatteryCharging, Box, Camera, CircleDot, Footprints, Layers, Mic, MicOff, Minus, Network, Pause, Play, Plus, RotateCcw, Send, SkipForward, Sparkles, Target, Zap } from 'lucide-react'
import { api, type Layout, type Snapshot } from '../api/client'
import { fmt, pct, ROBOT_COLORS, useSim } from '../stores/sim'
import { Warehouse3D } from '../scenes/warehouse/Warehouse3D'

export const ALGO_COLORS: Record<string, string> = {
  q_learning: '#19e5ff', sarsa: '#f34bda', expected_sarsa: '#29e6a0', ensemble: '#ffb84d', ensemble_vote: '#9b5cff',
}
export const ALGO_LABELS: Record<string, string> = {
  q_learning: 'Q-Learning', sarsa: 'SARSA', expected_sarsa: 'Expected SARSA', ensemble: 'Ensemble (Q-avg)', ensemble_vote: 'Ensemble (vote)',
}

export function Panel({ title, icon, right, children, className = '' }: { title?: string; icon?: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`panel p-3.5 flex flex-col min-w-0 ${className}`}>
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

/* ---------------------------------------------------------------- KPI */
export function Kpi({ label, value, sub, icon, color }: { label: string; value: string; sub?: string; icon: ReactNode; color: string }) {
  return (
    <div className="panel px-4 py-3 flex items-center gap-3 min-w-0">
      <div className="w-11 h-11 shrink-0 rounded-xl grid place-items-center" style={{ background: `${color}22`, border: `1px solid ${color}88`, boxShadow: `0 0 16px ${color}44`, color }}>{icon}</div>
      <div className="min-w-0">
        <div className="text-[12px] text-slate-400 font-display truncate">{label}</div>
        <div className="font-display font-extrabold text-[24px] leading-tight" style={{ color }}>{value}</div>
        {sub && <div className="text-[10.5px] text-slate-500 truncate">{sub}</div>}
      </div>
    </div>
  )
}

export function KpiRow() {
  const { snapshot, session, config } = useSim()
  const active = snapshot?.robots.filter(r => r.status === 'active').length ?? 0
  const total = snapshot?.robots.length ?? config?.num_robots ?? 2
  return (
    <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
      <Kpi label="Active Robots" value={`${active} / ${total}`} sub="in the current episode" icon={<Network size={22} />} color="#19e5ff" />
      <Kpi label="Success Rate" value={pct(session?.success_rate)} sub={`live session · ${session?.episodes ?? 0} episodes`} icon={<Target size={22} />} color="#29e6a0" />
      <Kpi label="Avg Reward" value={fmt(session?.avg_reward)} sub="team reward / episode" icon={<Zap size={22} />} color="#ffb84d" />
      <Kpi label="Deliveries" value={String(session?.deliveries ?? 0)} sub="this session" icon={<Box size={22} />} color="#f34bda" />
    </div>
  )
}

/* ---------------------------------------------------------------- OMNI companion */
function OmniFace({ talking }: { talking: boolean }) {
  return (
    <svg viewBox="0 0 160 170" className="w-[130px] h-[140px] drop-shadow-[0_0_24px_rgba(25,229,255,.45)]" style={{ animation: 'omni-float 4s ease-in-out infinite' }}>
      <defs>
        <linearGradient id="og-body" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#f4f8ff" /><stop offset="1" stopColor="#b9c6e0" /></linearGradient>
        <radialGradient id="og-eye"><stop offset="0" stopColor="#c9fbff" /><stop offset=".55" stopColor="#19e5ff" /><stop offset="1" stopColor="#1060ff" /></radialGradient>
      </defs>
      <line x1="80" y1="6" x2="80" y2="24" stroke="#9fb3d6" strokeWidth="3" />
      <circle cx="80" cy="6" r="5" fill="#19e5ff"><animate attributeName="opacity" values="1;.3;1" dur="1.4s" repeatCount="indefinite" /></circle>
      <rect x="22" y="22" width="116" height="88" rx="38" fill="url(#og-body)" />
      <rect x="34" y="36" width="92" height="58" rx="26" fill="#0b1430" />
      <ellipse cx="62" cy="64" rx="11" ry={talking ? 9 : 12} fill="url(#og-eye)"><animate attributeName="ry" values="12;12;1;12" keyTimes="0;.92;.96;1" dur="4s" repeatCount="indefinite" /></ellipse>
      <ellipse cx="98" cy="64" rx="11" ry={talking ? 9 : 12} fill="url(#og-eye)"><animate attributeName="ry" values="12;12;1;12" keyTimes="0;.92;.96;1" dur="4s" repeatCount="indefinite" /></ellipse>
      <path d={talking ? 'M68 82 Q80 92 92 82' : 'M70 83 Q80 88 90 83'} stroke="#19e5ff" strokeWidth="3" fill="none" strokeLinecap="round" />
      <rect x="14" y="56" width="10" height="26" rx="5" fill="#3478ff" /><rect x="136" y="56" width="10" height="26" rx="5" fill="#3478ff" />
      <path d="M50 112 Q80 104 110 112 L104 150 Q80 158 56 150 Z" fill="url(#og-body)" />
      <circle cx="80" cy="130" r="9" fill="#0b1430" stroke="#19e5ff" strokeWidth="2.5" />
      <ellipse cx="80" cy="164" rx="34" ry="5" fill="#19e5ff" opacity=".35" />
    </svg>
  )
}

export function Omni() {
  const { control, status, refreshAgents } = useSim()
  const [reply, setReply] = useState('Hi! I am OMNI, your warehouse assistant. How can I help you today?')
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const send = async (t: string) => {
    if (!t.trim()) return
    setBusy(true)
    try { setReply((await api.command(t)).reply) } catch (e: any) { setReply(`I could not reach the backend: ${e.message}`) }
    setBusy(false); setText(''); refreshAgents()
  }
  const start = async () => {
    if (status === 'paused') await control('resume'); else await control('start')
    setReply(status === 'paused' ? 'Resuming the simulation.' : 'Simulation started. Watch the robots go!')
  }
  return (
    <div className="panel p-3.5 flex flex-col items-center relative overflow-hidden">
      <div className="absolute inset-x-0 bottom-0 h-28 bg-gradient-to-t from-cyan/10 to-transparent pointer-events-none" />
      <div className="self-stretch rounded-xl p-3 mb-1 text-[13px] leading-snug border border-cyan/40 bg-bg/70 shadow-[0_0_14px_rgba(25,229,255,.2)] relative">
        <div className="font-display font-bold text-cyan text-[12px] mb-1 flex items-center gap-1"><Sparkles size={13} /> OMNI</div>
        <div className="min-h-[36px]">{busy ? '…' : reply}</div>
        <div className="absolute -bottom-2 left-1/2 -translate-x-1/2 w-4 h-4 rotate-45 bg-bg border-r border-b border-cyan/40" />
      </div>
      <OmniFace talking={busy} />
      <div className="self-stretch flex flex-col gap-1.5 mt-1">
        <button className="btn-neon justify-start" onClick={start} disabled={status === 'running'}><Play size={15} className="text-emerald" /> Start Simulation</button>
        <button className="btn-neon justify-start" onClick={() => send('show robot status')}><CircleDot size={15} className="text-cyan" /> Show Robot Status</button>
        <button className="btn-neon justify-start" onClick={() => send('increase difficulty')}><Layers size={15} className="text-amber" /> Increase Difficulty</button>
        <form className="flex gap-1.5 mt-0.5" onSubmit={e => { e.preventDefault(); send(text) }}>
          <input className="neon flex-1 min-w-0" placeholder="Or type any command…" value={text} onChange={e => setText(e.target.value)} />
          <button className="btn-neon px-2.5" aria-label="Send"><Send size={15} /></button>
        </form>
      </div>
    </div>
  )
}

/* ---------------------------------------------------------------- 3D view panel */
export function WarehouseView({ height = 470, title = 'Live Warehouse · Digital Twin' }: { height?: number | string; title?: string }) {
  const { layout, snapshot, config, selectedRobot, selectRobot, status } = useSim()
  const [mode, setMode] = useState<'3d' | 'top'>('3d')
  const [resetKey, setResetKey] = useState(0)
  const [zoom, setZoom] = useState(1)
  return (
    <div className="panel p-0 overflow-hidden relative" style={{ height }}>
      <div className="absolute top-3 left-3 z-10 flex items-center gap-2">
        <span className="chip !py-1 !text-[12px]"><span className={`w-2 h-2 rounded-full ${status === 'running' ? 'bg-emerald pulse-dot' : 'bg-amber'}`} />{title}</span>
        {snapshot && <span className="chip !py-1 !text-[12px] capitalize">{snapshot.difficulty} · seed {snapshot.seed}</span>}
      </div>
      <div className="absolute top-3 right-3 z-10 flex gap-1.5">
        {(['3d', 'top'] as const).map(m => (
          <button key={m} onClick={() => setMode(m)} className={`btn-neon !px-2.5 !py-1.5 ${mode === m ? '!border-cyan !bg-blue/40' : ''}`}>{m === '3d' ? '3D' : '2D'}</button>
        ))}
        <button className="btn-neon !px-2 !py-1.5" title="Reset camera" onClick={() => { setZoom(1); setResetKey(k => k + 1) }}><Camera size={15} /></button>
        <button className="btn-neon !px-2 !py-1.5" title="Zoom in" onClick={() => setZoom(z => Math.min(2.2, z + 0.2))}><Plus size={15} /></button>
        <button className="btn-neon !px-2 !py-1.5" title="Zoom out" onClick={() => setZoom(z => Math.max(0.6, z - 0.2))}><Minus size={15} /></button>
      </div>
      {layout ? (
        <Warehouse3D key={zoom} layout={layout} snapshot={snapshot} speed={config?.speed ?? 4} mode={mode} resetKey={resetKey}
          selected={selectedRobot} onSelect={selectRobot} zoom={zoom} />
      ) : (
        <div className="h-full grid place-items-center text-slate-400 text-sm">Connecting to the backend…</div>
      )}
      {!snapshot && layout && (
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2 chip">Press <b className="text-emerald">Start Simulation</b> to spawn the robots</div>
      )}
    </div>
  )
}

/* ---------------------------------------------------------------- 2D map (mini-map + full 2D page) */
export function GridMap({ layout, snapshot, size = 220, showLabels = false }: { layout: Layout; snapshot: Snapshot | null; size?: number; showLabels?: boolean }) {
  const c = size / 12
  const blocked = new Set(snapshot?.blocked.map(([x, y]) => `${x},${y}`))
  const chargers = snapshot?.chargers ?? layout.chargers.map(ch => ({ ...ch, online: true }))
  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="w-full h-auto rounded-lg" style={{ background: '#070d22' }}>
      {Array.from({ length: 13 }).map((_, i) => (
        <g key={i} stroke="#1f5fff" strokeOpacity={0.18}><line x1={i * c} y1={0} x2={i * c} y2={size} /><line x1={0} y1={i * c} x2={size} y2={i * c} /></g>
      ))}
      {layout.shelves.map(([x, y]) => <rect key={`s${x}-${y}`} x={x * c + 1} y={y * c + 1} width={c - 2} height={c - 2} rx={2} fill="#2f63d8" opacity={0.75} />)}
      {layout.pickups.map(p => <g key={p.id}><rect x={p.x * c + 1} y={p.y * c + 1} width={c - 2} height={c - 2} rx={2} fill="#19e5ff" opacity={0.35} stroke="#19e5ff" />{showLabels && <text x={p.x * c + c / 2} y={p.y * c + c * 0.65} fontSize={c * 0.38} textAnchor="middle" fill="#fff">{p.id}</text>}</g>)}
      {layout.deliveries.map(d => <g key={d.id}><rect x={d.x * c + 1} y={d.y * c + 1} width={c - 2} height={c - 2} rx={2} fill="#ffb84d" opacity={0.35} stroke="#ffb84d" />{showLabels && <text x={d.x * c + c / 2} y={d.y * c + c * 0.65} fontSize={c * 0.38} textAnchor="middle" fill="#fff">{d.id}</text>}</g>)}
      {chargers.map(ch => <g key={ch.id}><rect x={ch.x * c + 1} y={ch.y * c + 1} width={c - 2} height={c - 2} rx={2} fill={ch.online ? '#29e6a0' : '#ff496f'} opacity={0.4} stroke={ch.online ? '#29e6a0' : '#ff496f'} /><text x={ch.x * c + c / 2} y={ch.y * c + c * 0.7} fontSize={c * 0.55} textAnchor="middle" fill="#fff">⚡</text></g>)}
      {[...blocked].map(k => { const [x, y] = k.split(',').map(Number); return <g key={`b${k}`}><rect x={x * c + 1} y={y * c + 1} width={c - 2} height={c - 2} fill="#ff496f" opacity={0.3} /><path d={`M${x * c + 3} ${y * c + 3}L${x * c + c - 3} ${y * c + c - 3}M${x * c + c - 3} ${y * c + 3}L${x * c + 3} ${y * c + c - 3}`} stroke="#ff496f" strokeWidth={1.5} /></g> })}
      {snapshot?.obstacles.map(o => <g key={o.id}><rect x={o.next_x * c + 2} y={o.next_y * c + 2} width={c - 4} height={c - 4} fill="none" stroke="#ff496f" strokeDasharray="2 2" /><rect x={o.x * c + c * 0.18} y={o.y * c + c * 0.18} width={c * 0.64} height={c * 0.64} rx={2} fill="#ffb000" /></g>)}
      {snapshot?.robots.map(r => {
        const col = ROBOT_COLORS[r.id].main
        return (
          <g key={r.id}>
            {r.path.length > 1 && <polyline points={r.path.map(([x, y]) => `${x * c + c / 2},${y * c + c / 2}`).join(' ')} fill="none" stroke={col} strokeWidth={2} strokeOpacity={0.85} strokeLinejoin="round" />}
            {r.target && <circle cx={r.target.x * c + c / 2} cy={r.target.y * c + c / 2} r={c * 0.3} fill="none" stroke={col} strokeWidth={1.5} strokeDasharray="3 2" />}
            <circle cx={r.x * c + c / 2} cy={r.y * c + c / 2} r={c * 0.36} fill={col} stroke="#fff" strokeWidth={1.2} style={{ transition: 'cx .25s, cy .25s', filter: `drop-shadow(0 0 4px ${col})` }} />
            {r.carrying && <rect x={r.x * c + c / 2 - c * 0.14} y={r.y * c + c / 2 - c * 0.14} width={c * 0.28} height={c * 0.28} fill="#c99a5e" style={{ transition: 'x .25s, y .25s' }} />}
          </g>
        )
      })}
    </svg>
  )
}

export function MapLegend() {
  const items = [['#19e5ff', 'Robo #1'], ['#f34bda', 'Robo #2'], ['#2f63d8', 'Shelf'], ['#19e5ff80', 'Pickup'], ['#ffb84d80', 'Delivery'], ['#29e6a0', 'Charger'], ['#ffb000', 'Forklift'], ['#ff496f', 'Blocked']]
  return (
    <div className="grid grid-cols-4 gap-x-2 gap-y-1 mt-2 text-[10.5px] text-slate-300">
      {items.map(([c, l]) => <span key={l} className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: c }} />{l}</span>)}
    </div>
  )
}

export function MiniMap() {
  const { layout, snapshot } = useSim()
  return (
    <Panel title="Warehouse Map" icon={<Layers size={16} />}>
      {layout ? <GridMap layout={layout} snapshot={snapshot} /> : <div className="h-40" />}
      <MapLegend />
    </Panel>
  )
}

/* ---------------------------------------------------------------- inspector */
export function RobotInspector() {
  const { snapshot, selectedRobot, selectRobot, lastActions } = useSim()
  const robots = snapshot?.robots ?? []
  const r = robots.find(x => x.id === selectedRobot) ?? robots[0]
  const col = r ? ROBOT_COLORS[r.id].main : '#19e5ff'
  const pkg = snapshot?.packages.find(p => p.robot_id === r?.id && p.state !== 'delivered')
  const batt = r?.battery_pct ?? 0
  return (
    <Panel title="Robot Inspector" icon={<CircleDot size={16} />} right={
      <div className="flex gap-1">{['robot_1', 'robot_2'].map(id => (
        <button key={id} onClick={() => selectRobot(id)} className="text-[11px] font-display font-bold px-2 py-0.5 rounded-md border"
          style={{ borderColor: ROBOT_COLORS[id].main, color: selectedRobot === id ? '#050816' : ROBOT_COLORS[id].main, background: selectedRobot === id ? ROBOT_COLORS[id].main : 'transparent' }}>
          {ROBOT_COLORS[id].label}</button>))}</div>}>
      {!r ? <div className="text-sm text-slate-400 py-6 text-center">No robot spawned yet.</div> : (
        <div className="flex flex-col gap-2 text-[13px]">
          <div className="flex items-center gap-3">
            <div className="w-12 h-12 rounded-xl grid place-items-center font-display font-black text-lg" style={{ background: `${col}22`, border: `1.5px solid ${col}`, color: col, boxShadow: `0 0 14px ${col}66` }}>{r.id.slice(-1)}</div>
            <div>
              <div className="font-display font-bold text-[16px]" style={{ color: col }}>{ROBOT_COLORS[r.id].label}</div>
              <div className="text-slate-400 text-[11.5px] capitalize">Status: <b style={{ color: r.status === 'active' ? '#29e6a0' : r.status === 'finished' ? '#19e5ff' : '#ff496f' }}>{r.status}</b> · {r.anim}</div>
            </div>
          </div>
          <div>
            <div className="flex justify-between text-[11.5px] text-slate-400"><span className="flex items-center gap-1"><BatteryCharging size={13} /> Battery</span><b className="text-white">{batt.toFixed(0)}%</b></div>
            <div className="h-2 rounded-full bg-white/10 mt-1 overflow-hidden"><div className="h-full rounded-full transition-all" style={{ width: `${batt}%`, background: batt > 50 ? '#29e6a0' : batt > 25 ? '#ffb84d' : '#ff496f' }} /></div>
          </div>
          <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 text-[12px]">
            <dt className="text-slate-400">Task</dt><dd className="text-right font-semibold truncate">{r.task ?? '—'}</dd>
            <dt className="text-slate-400">Destination</dt><dd className="text-right font-semibold">{r.target ? `${r.target.name} (${r.target.x},${r.target.y})` : '—'}</dd>
            <dt className="text-slate-400">Position</dt><dd className="text-right font-semibold">({r.x}, {r.y}) · {r.heading}</dd>
            <dt className="text-slate-400">Carrying</dt><dd className="text-right font-semibold">{r.carrying ? 'Package' : 'Empty'}</dd>
            <dt className="text-slate-400">Last action</dt><dd className="text-right font-semibold">{lastActions[r.id] ?? r.last_action ?? '—'}</dd>
            <dt className="text-slate-400">Deadline</dt><dd className={`text-right font-semibold ${pkg?.overdue ? 'text-danger' : ''}`}>{pkg ? `t=${pkg.deadline}${pkg.overdue ? ' (late)' : ''}` : '—'}</dd>
            <dt className="text-slate-400">Reward</dt><dd className="text-right font-semibold text-amber">{r.total_reward.toFixed(1)}</dd>
            <dt className="text-slate-400">Deliveries</dt><dd className="text-right font-semibold text-emerald">{r.deliveries}</dd>
          </dl>
        </div>
      )}
    </Panel>
  )
}

/* ---------------------------------------------------------------- charts */
const tooltipStyle = { background: '#0c1530', border: '1px solid rgba(52,120,255,.5)', borderRadius: 8, fontSize: 12 }

export function TrainingChart({ height = 190, metric = 'success_rate' }: { height?: number; metric?: 'success_rate' | 'avg_reward' | 'avg_deliveries' }) {
  const { results } = useSim()
  const data = useMemo(() => {
    const curves = results?.training_curves?.curves as Record<string, any[]> | undefined
    if (!curves) return []
    const names = Object.keys(curves)
    return curves[names[0]].map((p: any, i: number) => {
      const row: any = { episode: p.episode }
      names.forEach(n => { const v = curves[n][i]?.[metric]; row[n] = metric === 'success_rate' ? +(100 * v).toFixed(1) : +v.toFixed(2) })
      return row
    })
  }, [results, metric])
  if (!data.length) return <div className="text-sm text-slate-400 py-8 text-center">No training results yet. Run <code>python -m app.training.train</code>.</div>
  const keys = Object.keys(data[0]).filter(k => k !== 'episode')
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 5, right: 8, left: -18, bottom: 0 }}>
        <CartesianGrid stroke="#1f5fff" strokeOpacity={0.15} />
        <XAxis dataKey="episode" stroke="#7b8bb5" fontSize={10} tickFormatter={v => `${v / 1000}k`} />
        <YAxis stroke="#7b8bb5" fontSize={10} unit={metric === 'success_rate' ? '%' : ''} />
        <Tooltip contentStyle={tooltipStyle} labelFormatter={v => `Episode ${v}`} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {keys.map(k => <Line key={k} dataKey={k} name={ALGO_LABELS[k] ?? k} stroke={ALGO_COLORS[k]} dot={false} strokeWidth={2} isAnimationActive={false} />)}
      </LineChart>
    </ResponsiveContainer>
  )
}

export function AlgoCompare({ height = 190, difficulty = 'easy', metric = 'success_rate' }: { height?: number; difficulty?: string; metric?: 'success_rate' | 'robot_success_rate' | 'avg_reward' }) {
  const { results } = useSim()
  const ev = results?.evaluation?.evaluation as Record<string, Record<string, any>> | undefined
  if (!ev) return <div className="text-sm text-slate-400 py-8 text-center">No evaluation results yet.</div>
  const data = Object.entries(ev).map(([k, v]) => ({
    key: k, name: (ALGO_LABELS[k] ?? k).replace('Ensemble ', 'Ens. '),
    value: metric === 'avg_reward' ? +v[difficulty][metric].toFixed(1) : +(100 * v[difficulty][metric]).toFixed(1),
  }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 5, right: 8, left: -18, bottom: 0 }}>
        <CartesianGrid stroke="#1f5fff" strokeOpacity={0.15} vertical={false} />
        <XAxis dataKey="name" stroke="#7b8bb5" fontSize={10} interval={0} />
        <YAxis stroke="#7b8bb5" fontSize={10} unit={metric === 'avg_reward' ? '' : '%'} />
        <Tooltip contentStyle={tooltipStyle} cursor={{ fill: 'rgba(52,120,255,.1)' }} />
        <Bar dataKey="value" name={metric.replace(/_/g, ' ')} radius={[6, 6, 0, 0]} isAnimationActive={false}
          shape={(p: any) => <rect x={p.x} y={p.y} width={p.width} height={p.height} rx={5} fill={ALGO_COLORS[p.payload.key]} style={{ filter: `drop-shadow(0 0 6px ${ALGO_COLORS[p.payload.key]})` }} />} />
      </BarChart>
    </ResponsiveContainer>
  )
}

/* ---------------------------------------------------------------- controls */
export function SimControls() {
  const { status, config, configure, control, agents } = useSim()
  const running = status === 'running'
  return (
    <Panel title="Simulation Controls" icon={<Play size={16} />}>
      <div className="grid grid-cols-4 gap-1.5">
        <button className="btn-neon !text-emerald" disabled={running} onClick={() => control(status === 'paused' ? 'resume' : 'start')}><Play size={16} /></button>
        <button className="btn-neon !text-amber" disabled={!running} onClick={() => control('pause')}><Pause size={16} /></button>
        <button className="btn-neon" disabled={running} onClick={() => control('step')} title="Single step"><SkipForward size={16} /></button>
        <button className="btn-neon !text-danger" onClick={() => control('reset')}><RotateCcw size={16} /></button>
      </div>
      <label className="text-[11.5px] text-slate-400 mt-3 flex justify-between">Speed <b className="text-white">{config?.speed ?? 4} ticks/s</b></label>
      <input type="range" className="neon w-full" min={1} max={20} step={1} value={config?.speed ?? 4} onChange={e => configure({ speed: +e.target.value })} />
      <div className="grid grid-cols-2 gap-2 mt-2">
        <label className="text-[11.5px] text-slate-400">Policy
          <select className="neon w-full mt-0.5" value={config?.agent ?? 'ensemble'} onChange={e => configure({ agent: e.target.value })}>
            {(agents.length ? agents : Object.keys(ALGO_LABELS).map(id => ({ id, label: ALGO_LABELS[id], trained: true } as any))).map(a => (
              <option key={a.id} value={a.id} disabled={!a.trained}>{a.label}{a.trained ? '' : ' (untrained)'}</option>
            ))}
          </select>
        </label>
        <label className="text-[11.5px] text-slate-400">Robots
          <select className="neon w-full mt-0.5" value={config?.num_robots ?? 2} onChange={e => configure({ num_robots: +e.target.value })}>
            <option value={1}>1 robot</option><option value={2}>2 robots</option>
          </select>
        </label>
      </div>
      <div className="flex flex-col gap-1.5 mt-2.5 text-[12px]">
        <Toggle on={!!config?.online_learning} label="Online learning (fork & update Q live)" onChange={v => configure({ online_learning: v })} />
        <Toggle on={!!config?.adaptive_difficulty} label="Adaptive difficulty" onChange={v => configure({ adaptive_difficulty: v })} />
      </div>
    </Panel>
  )
}

function Toggle({ on, label, onChange }: { on: boolean; label: string; onChange: (v: boolean) => void }) {
  return (
    <button onClick={() => onChange(!on)} className="flex items-center gap-2 text-left">
      <span className={`w-8 h-[18px] rounded-full relative transition-colors ${on ? 'bg-cyan/70' : 'bg-white/15'}`}>
        <span className={`absolute top-[2px] w-[14px] h-[14px] rounded-full bg-white transition-all ${on ? 'left-[16px]' : 'left-[2px]'}`} />
      </span>
      <span className={on ? 'text-white' : 'text-slate-400'}>{label}</span>
    </button>
  )
}

/* ---------------------------------------------------------------- voice */
export function VoicePanel({ big = false }: { big?: boolean }) {
  const { refreshAgents } = useSim()
  const [listening, setListening] = useState(false)
  const [heard, setHeard] = useState('')
  const [reply, setReply] = useState('')
  const rec = useRef<any>(null)
  const SR = typeof window !== 'undefined' ? ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition) : null
  useEffect(() => () => rec.current?.abort?.(), [])
  const toggle = () => {
    if (!SR) { setReply('Speech recognition is not available in this browser. Use the text box in the OMNI panel.'); return }
    if (listening) { rec.current?.stop(); return }
    const r = new SR(); r.lang = 'en-US'; r.interimResults = false; r.maxAlternatives = 1
    r.onresult = async (e: any) => {
      const t = e.results[0][0].transcript; setHeard(t)
      try { setReply((await api.command(t)).reply); refreshAgents() } catch (err: any) { setReply(err.message) }
    }
    r.onerror = (e: any) => setReply(`Microphone error: ${e.error}`)
    r.onend = () => setListening(false)
    rec.current = r; r.start(); setListening(true)
  }
  return (
    <Panel title="Voice Control" icon={<Mic size={16} />} right={<span className="text-[10px] px-1.5 py-0.5 rounded bg-amber/15 text-amber border border-amber/40 font-bold">GMM-HMM: not implemented</span>}>
      <div className="flex items-center gap-3">
        <button onClick={toggle} className={`shrink-0 w-14 h-14 rounded-full grid place-items-center border-2 transition-all ${listening ? 'border-danger bg-danger/20 shadow-[0_0_22px_rgba(255,73,111,.6)]' : 'border-cyan bg-cyan/10 shadow-[0_0_18px_rgba(25,229,255,.35)]'}`}>
          {listening ? <MicOff size={22} className="text-danger" /> : <Mic size={22} className="text-cyan" />}
        </button>
        <div className="flex items-end gap-[3px] h-10 flex-1">
          {Array.from({ length: big ? 40 : 22 }).map((_, i) => (
            <span key={i} className="flex-1 rounded-full bg-gradient-to-t from-blue to-cyan origin-bottom"
              style={{ height: `${30 + ((i * 37) % 70)}%`, animation: listening ? `wave ${0.6 + (i % 5) * 0.12}s ease-in-out ${i * 0.04}s infinite` : 'none', opacity: listening ? 1 : 0.35, transform: listening ? undefined : 'scaleY(.3)' }} />
          ))}
        </div>
      </div>
      <div className="text-[11.5px] text-slate-400 mt-2.5 leading-snug">
        {heard ? <>Heard: <b className="text-white">“{heard}”</b><br /></> : null}
        {reply ? <span className="text-cyan">{reply}</span> : <>Click the mic and say <i>“start simulation”</i>, <i>“pause”</i> or <i>“show robot status”</i>. Uses the browser's speech recognizer, not the course GMM-HMM model.</>}
      </div>
    </Panel>
  )
}

/* ---------------------------------------------------------------- events */
const EVENT_COLOR: Record<string, string> = {
  delivery: '#29e6a0', pickup: '#19e5ff', collision: '#ff496f', battery_depleted: '#ff496f', deadline_missed: '#ffb84d',
  blockage: '#ff496f', charger_outage: '#ffb84d', charger_restored: '#29e6a0', episode_start: '#9b5cff', episode_end: '#9b5cff',
  charging: '#29e6a0', difficulty: '#f34bda', online_update: '#3478ff',
}
export function EventLog({ height = 200 }: { height?: number }) {
  const { events } = useSim()
  return (
    <Panel title="Live Event Log" icon={<Footprints size={16} />} right={<span className="text-[11px] text-slate-500">{events.length} events</span>}>
      <div className="overflow-auto scroll-thin flex flex-col gap-1 pr-1 text-[12px]" style={{ height }}>
        {events.length === 0 && <div className="text-slate-500 text-center py-6">No events yet.</div>}
        {events.map((e, i) => (
          <div key={i} className="flex gap-2 items-start px-2 py-1 rounded-md bg-white/[.03]">
            <span className="text-slate-500 font-mono text-[11px] shrink-0">{e.time}</span>
            <span className="w-1.5 h-1.5 rounded-full mt-1.5 shrink-0" style={{ background: EVENT_COLOR[e.type] ?? '#7b8bb5' }} />
            <span className="leading-snug">{e.robot_id && <b style={{ color: ROBOT_COLORS[e.robot_id]?.main }}>{ROBOT_COLORS[e.robot_id]?.label}: </b>}{e.message}</span>
          </div>
        ))}
      </div>
    </Panel>
  )
}

/* ---------------------------------------------------------------- bonus */
export function BonusTiles() {
  const { extensions, config } = useSim()
  const tiles = [
    { k: 'multi_agent', t: 'Multi-Agent', d: '2 robots, shared Q-table', icon: <Network size={20} />, c: '#19e5ff' },
    { k: 'online_learning', t: 'Online RL', d: config?.online_learning ? 'Live updates ON' : 'Toggle in controls', icon: <Zap size={20} />, c: '#29e6a0' },
    { k: 'adaptive_environment', t: 'Adaptive Env', d: config?.adaptive_difficulty ? 'Auto difficulty ON' : 'Toggle in controls', icon: <Layers size={20} />, c: '#ffb84d' },
    { k: 'hierarchical_rl', t: 'Hierarchical RL', d: 'Options / sub-goals', icon: <Sparkles size={20} />, c: '#9b5cff' },
  ]
  const badge: Record<string, [string, string]> = { implemented: ['Implemented', '#29e6a0'], partial: ['Partial', '#ffb84d'], not_implemented: ['Not implemented', '#7b8bb5'] }
  return (
    <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
      {tiles.map(t => {
        const st = extensions[t.k]?.status ?? 'not_implemented'
        const [bl, bc] = badge[st] ?? badge.not_implemented
        return (
          <div key={t.k} className={`panel px-3.5 py-3 flex items-center gap-3 ${st === 'not_implemented' ? 'opacity-60' : ''}`}>
            <div className="w-10 h-10 rounded-xl grid place-items-center shrink-0" style={{ color: t.c, background: `${t.c}1f`, border: `1px solid ${t.c}77` }}>{t.icon}</div>
            <div className="min-w-0">
              <div className="font-display font-bold text-[14px]">{t.t}</div>
              <div className="text-[11px] text-slate-400 truncate">{extensions[t.k]?.note ?? t.d}</div>
            </div>
            <span className="ml-auto text-[10px] font-bold px-1.5 py-0.5 rounded border whitespace-nowrap" style={{ color: bc, borderColor: `${bc}88` }}>{bl}</span>
          </div>
        )
      })}
    </div>
  )
}
