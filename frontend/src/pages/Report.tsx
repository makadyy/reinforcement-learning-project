import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion } from 'motion/react'
import { Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from 'recharts'
import { AlertTriangle, BatteryCharging, Bot, CheckCircle2, Clock, FileBarChart2, Gauge, Info, Lightbulb, ListChecks, Navigation, Play, RefreshCw, ShieldAlert, Sparkles, Target, TrendingUp, Volume2, XCircle } from 'lucide-react'
import { api, type PerformanceReport, type ReportInsight, type ReportRobot, type SavedReportSummary } from '../api/client'
import { ROBOT_COLORS, useSim } from '../stores/sim'
import { onlineChildText, type LoadedPolicy, type PolicyRow } from '../api/client'
import { boundReport, ciText, GROUP_TITLE, groupOf, REPORT_LABEL, type EvidenceGroup } from '../components/evidence'
import { TelemetryView } from '../components/policy'
import { useOmni } from '../stores/omni'
import { ALGO_COLORS } from '../components/charts'
import { EVENT_COLOR } from '../components/hud'
import { Chip, Empty, Item, Num, Panel, Stagger } from '../components/ui'

const pct = (v: number | null | undefined, d = 0) => (v == null ? '—' : `${(100 * v).toFixed(d)}%`)
const sign = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}`
const SEV: Record<ReportInsight['severity'], { c: string; icon: ReactNode }> = {
  good: { c: '#28e8a1', icon: <CheckCircle2 size={16} /> },
  info: { c: '#18e7ff', icon: <Info size={16} /> },
  warning: { c: '#ffb648', icon: <AlertTriangle size={16} /> },
  critical: { c: '#ff4d70', icon: <ShieldAlert size={16} /> },
}
const STATUS: Record<string, { label: string; c: string }> = {
  finished: { label: 'Finished', c: '#28e8a1' }, crashed: { label: 'Collision', c: '#ff4d70' }, depleted: { label: 'Battery depleted', c: '#ff4d70' },
  timeout: { label: 'Out of time', c: '#ffb648' }, active: { label: 'Active', c: '#18e7ff' },
}
const tip = { background: '#0a1430', border: '1px solid rgba(64,130,255,.5)', borderRadius: 10, fontSize: 12, color: '#e8eeff' }
const axis = { stroke: '#8a9bc4', fontSize: 11, tickLine: false, axisLine: { stroke: '#2a4a90' } }

/** Speaker button: reads a section's insights aloud on demand (never automatically). */
function Listen({ text }: { text: string }) {
  const o = useOmni()
  if (!text) return null
  return <button onClick={() => o.say(text, 'EXPLAINING')} title="Read this section aloud" className="text-slate-400 hover:text-cyan transition-colors"><Volume2 size={15} /></button>
}

function Kpi({ label, value, sub, color, icon }: { label: string; value: ReactNode; sub?: ReactNode; color: string; icon: ReactNode }) {
  return (
    <div className="rounded-xl border bg-white/[.03] px-3.5 py-3 relative overflow-hidden" style={{ borderColor: `${color}55`, boxShadow: `inset 0 0 22px ${color}12` }}>
      <div className="absolute -right-3 -top-3 w-16 h-16 rounded-full blur-2xl opacity-40" style={{ background: color }} />
      <div className="flex items-center gap-1.5 text-[12px] text-slate-300"><span style={{ color }}>{icon}</span>{label}</div>
      <div className="font-display font-extrabold text-[26px] leading-tight mt-1" style={{ color: '#fff', textShadow: `0 0 14px ${color}66` }}>{value}</div>
      {sub && <div className="text-[11px] text-slate-400 mt-0.5">{sub}</div>}
    </div>
  )
}

function Ring({ value, color, label }: { value: number | null; color: string; label: string }) {
  const r = 52, c = 2 * Math.PI * r, v = Math.max(0, Math.min(1, value ?? 0))
  return (
    <div className="relative w-[150px] h-[150px]">
      <svg viewBox="0 0 130 130" className="w-full h-full -rotate-90">
        <circle cx="65" cy="65" r={r} fill="none" stroke="rgba(52,120,255,.18)" strokeWidth="11" />
        <motion.circle cx="65" cy="65" r={r} fill="none" stroke={color} strokeWidth="11" strokeLinecap="round" strokeDasharray={c}
          initial={{ strokeDashoffset: c }} animate={{ strokeDashoffset: c * (1 - v) }} transition={{ duration: 1.1, ease: 'easeOut' }}
          style={{ filter: `drop-shadow(0 0 8px ${color})` }} />
      </svg>
      <div className="absolute inset-0 grid place-items-center text-center">
        <div><div className="font-display font-extrabold text-[30px] leading-none">{value == null ? '—' : `${Math.round(100 * v)}%`}</div>
          <div className="text-[11px] text-slate-400 mt-1">{label}</div></div>
      </div>
    </div>
  )
}

function Insights({ items }: { items: ReportInsight[] }) {
  if (!items.length) return <div className="text-[12.5px] text-slate-500">Nothing notable in this section.</div>
  return (
    <div className="flex flex-col gap-1.5">
      {items.map((o, i) => (
        <div key={i} className="flex gap-2 text-[12.5px] leading-snug">
          <span className="mt-[1px] shrink-0" style={{ color: SEV[o.severity].c }}>{SEV[o.severity].icon}</span>
          <span><span className="text-[10px] font-display font-bold uppercase tracking-wider mr-1.5 px-1.5 py-[1px] rounded border"
            style={{ color: o.kind === 'conclusion' ? '#c45cff' : '#8fb4ff', borderColor: o.kind === 'conclusion' ? '#c45cff66' : '#3478ff66' }}>{o.kind}</span>
            <span className="text-slate-200">{o.text}</span></span>
        </div>
      ))}
    </div>
  )
}

function RobotCard({ r }: { r: ReportRobot }) {
  const look = ROBOT_COLORS[r.id] ?? ROBOT_COLORS.robot_1
  const st = STATUS[r.status] ?? { label: r.status, c: '#7b8bb5' }
  const acts = Object.entries(r.actions).sort((a, b) => b[1] - a[1])
  const total = acts.reduce((s, [, n]) => s + n, 0) || 1
  const ACT_C: Record<string, string> = { UP: '#3478ff', DOWN: '#4f8bff', LEFT: '#18e7ff', RIGHT: '#5fd8ff', WAIT: '#7b8bb5', CHARGE: '#28e8a1', PICKUP: '#ffb648', DELIVER: '#ee4ddb' }
  return (
    <div className="rounded-xl border p-3.5 bg-white/[.025]" style={{ borderColor: `${look.main}66`, boxShadow: `0 0 18px ${look.main}1f` }}>
      <div className="flex items-center gap-2">
        <Bot size={18} style={{ color: look.main }} />
        <span className="font-display font-bold text-[16px]">{look.label}</span>
        <span className="ml-auto text-[11.5px] font-display font-bold px-2 py-0.5 rounded-md border" style={{ color: st.c, borderColor: `${st.c}88`, background: `${st.c}14` }}>{st.label}</span>
      </div>
      <div className="grid grid-cols-4 gap-2 mt-3 text-center">
        {[['Delivered', `${r.deliveries}/${r.packages}`], ['Reward', sign(r.reward)], ['Active steps', String(r.active_steps)], ['Collisions', String(r.collisions)]].map(([l, v]) => (
          <div key={l} className="rounded-lg bg-white/[.04] border border-blue/20 py-1.5"><div className="text-[10.5px] text-slate-400">{l}</div><div className="font-display font-bold text-[15px]">{v}</div></div>
        ))}
      </div>
      <div className="mt-3">
        <div className="flex justify-between text-[11px] text-slate-400"><span className="flex items-center gap-1"><BatteryCharging size={12} /> Battery {r.battery_start}% → {r.battery_end}%</span><span>min {r.battery_min}% · energy consumed {r.energy_consumed.toFixed(1)} units · charged {r.energy_charged.toFixed(1)} units · net battery change {r.battery_net_change_pct.toFixed(1)} pp</span></div>
        <div className="h-2 rounded-full bg-white/10 mt-1 overflow-hidden relative">
          <motion.div className="h-full rounded-full" initial={{ width: 0 }} animate={{ width: `${r.battery_end}%` }} transition={{ duration: 0.9 }}
            style={{ background: r.battery_end < 25 ? '#ff4d70' : r.battery_end < 50 ? '#ffb648' : '#28e8a1' }} />
          <span className="absolute top-0 bottom-0 w-[2px] bg-white/70" style={{ left: `${r.battery_min}%` }} title="minimum" />
        </div>
      </div>
      {r.failure_reason && <div className="mt-3 rounded-lg border border-rose-400/35 bg-rose-400/[.06] px-2.5 py-2 text-[11.5px] text-rose-100">
        <b>Failure:</b> {r.failure_reason} · Step {r.failure_step ?? '—'}
        {r.failure_position ? ` · Position (${r.failure_position[0]}, ${r.failure_position[1]})` : ''}
      </div>}
      <div className="mt-3">
        <div className="text-[11px] text-slate-400 mb-1">Policy actions ({r.active_steps} active steps)</div>
        <div className="flex h-3 rounded-full overflow-hidden">
          {acts.map(([a, n]) => <div key={a} title={`${a}: ${n}`} style={{ width: `${(100 * n) / total}%`, background: ACT_C[a] ?? '#7b8bb5' }} />)}
        </div>
        <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 mt-1.5">
          {acts.map(([a, n]) => <span key={a} className="text-[10.5px] text-slate-400 flex items-center gap-1"><span className="w-2 h-2 rounded-sm" style={{ background: ACT_C[a] ?? '#7b8bb5' }} />{a} {n}</span>)}
        </div>
      </div>
      <div className="grid grid-cols-4 gap-2 mt-3 text-[11px] text-slate-300">
        <span>Moves <b className="text-white">{r.moves}</b></span><span>Waits <b className="text-white">{r.waits}</b></span>
        <span>Charging <b className="text-white">{r.charge_steps}</b></span><span>Longest stall <b className="text-white">{r.longest_stall}</b></span>
        <span>Overdue <b className="text-white">{r.overdue}</b></span><span>Invalid <b className="text-white">{r.invalid_actions}</b></span>
        <span>Collisions <b className="text-white">{r.collisions}</b></span><span>Yielded <b className="text-white">{r.yielded_moves}</b></span>
        <span>Packages <b className="text-white">{r.packages}</b></span>
      </div>
    </div>
  )
}

/** The episode's policy identity as recorded by the backend at episode start (report.episode.policy). */
function PolicyIdentity({ p, fallback }: { p: LoadedPolicy | null | undefined; fallback: string }) {
  if (!p) return <div className="text-[12.5px] text-slate-400">This report has no recorded policy identity (older report format). Policy label: {fallback}.</div>
  const child = p.runtime_weights === 'online_child' || p.online_child
  const rows: [string, ReactNode][] = [
    ['Policy', <b style={{ color: ALGO_COLORS[p.agent] ?? '#fff' }}>{p.label}</b>],
    ['Family', p.family ?? '—'],
    ['Robots', p.num_robots === 1 ? '1 · solo' : p.num_robots === 2 ? '2 · paired' : '—'],
    ['Encoder', p.encoder],
    [child ? 'Parent checkpoint' : 'Checkpoint', <span>{p.checkpoint_id ?? '—'}{p.certified_baseline && <span className="ml-1.5 text-[10px] text-emerald border border-emerald/50 rounded px-1">CERTIFIED BASELINE</span>}</span>],
    ['Runtime weights', child ? <span className="text-amber">{onlineChildText(p)}</span> : p.runtime_weights === 'frozen_checkpoint' ? 'frozen checkpoint files' : (p.runtime_weights ?? 'not recorded')],
  ]
  if (p.training_episodes != null) rows.push(['Training', `${p.training_episodes.toLocaleString()} episodes · seed ${p.training_seed ?? '—'}`])
  if (p.sha256_by_robot) rows.push([child ? 'Parent SHA-256' : 'SHA-256', <span className="font-mono text-[10.5px]">{Object.entries(p.sha256_by_robot).map(([r, h]) => `${r.replace('robot_', 'R')} ${h.slice(0, 12)}…`).join(' · ')}</span>])
  return (
    <table className="w-full text-[12.5px]"><tbody>
      {rows.map(([l, v]) => <tr key={l} className="border-t border-blue/10"><td className="py-1 text-slate-400 pr-3 whitespace-nowrap">{l}</td><td className="text-slate-100">{v}</td></tr>)}
    </tbody></table>
  )
}

/** Registry evidence at this episode's difficulty, grouped by family, solo and paired in separate columns. */
function RegistryEvidence({ policies, difficulty, agent, robots }: { policies: PolicyRow[]; difficulty: string; agent: string; robots: number | undefined }) {
  if (!policies.length) return <Empty>GET /policies returned nothing.</Empty>
  const cell = (p: PolicyRow, n: number) => {
    const v = p.variants[String(n)]
    if (!v?.available) return <span className="text-slate-600" title={v?.reason ?? undefined}>unavailable</span>
    const b = boundReport(v)
    const l = b?.report.levels[difficulty as 'easy' | 'medium' | 'hard']
    if (!b || !l) return <span className="text-slate-500">{v.certified_baseline ? 'manifest-pinned (see guided block)' : 'no SHA-bound report'}</span>
    return <span><b>{l.team_count}/{l.n}</b> <span className="text-slate-500 text-[10.5px]">CI {ciText(l.team_ci95)} · {REPORT_LABEL[b.key]}</span></span>
  }
  return (
    <table className="w-full text-[12px]">
      <thead><tr className="text-slate-400 text-left"><th className="font-normal pb-1">Group / policy</th><th className="font-normal">Solo · team successes ({difficulty})</th><th className="font-normal">Paired · team successes ({difficulty})</th></tr></thead>
      <tbody>{(['certified', 'compact', 'ensemble', 'hrl'] as EvidenceGroup[]).flatMap(g => {
        const rows = policies.filter(p => [1, 2].some(n => groupOf(p, p.variants[String(n)]) === g))
        if (!rows.length) return []
        return [<tr key={g}><td colSpan={3} className="pt-2 text-[10.5px] font-display font-bold uppercase tracking-wider text-cyan/80">{GROUP_TITLE[g]}</td></tr>,
          ...rows.map(p => (
            <tr key={`${g}-${p.id}`} className="border-t border-blue/10">
              <td className="py-1 font-display font-bold" style={{ color: ALGO_COLORS[p.id] }}>{p.label}</td>
              {[1, 2].map(n => <td key={n} className={p.id === agent && robots === n ? 'bg-cyan/[.08]' : ''}>{groupOf(p, p.variants[String(n)]) === g ? cell(p, n) : <span className="text-slate-700">·</span>}
                {p.id === agent && robots === n && <span className="ml-1 text-[10px] text-cyan border border-cyan/50 rounded px-1">THIS EPISODE</span>}</td>)}
            </tr>))]
      })}</tbody>
    </table>
  )
}

export default function ReportPage() {
  const nav = useNavigate()
  const o = useOmni()
  const [rep, setRep] = useState<PerformanceReport | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [savedReports, setSavedReports] = useState<SavedReportSummary[]>([])
  const [selectedReportId, setSelectedReportId] = useState('')
  const { policies, policiesError, refreshPolicies } = useSim()
  useEffect(() => { refreshPolicies() }, [refreshPolicies])
  const load = useCallback((reportId?: string) => {
    setLoading(true)
    Promise.all([api.report(reportId), api.reports(50)])
      .then(([r, saved]) => {
        setRep(r); setSavedReports(saved.reports); setErr(null)
        setSelectedReportId(r.available ? (r.episode.report_id ?? '') : '')
      })
      .catch(e => setErr(e.message)).finally(() => setLoading(false))
  }, [])
  useEffect(() => load(), [load])
  // refresh automatically when a new episode report arrives
  useEffect(() => { if (o.report) load() }, [o.report?.at]) // eslint-disable-line react-hooks/exhaustive-deps

  const header = (
    <Item className="flex items-center gap-3 flex-wrap">
      <h1 className="font-display font-bold text-[24px] flex items-center gap-2.5"><FileBarChart2 className="text-cyan" /> Performance Report</h1>
      {rep?.available && <>
        <Chip>Episode <b>{rep.episode.episode}</b></Chip>
        <Chip tone="amber"><span className="capitalize">{rep.episode.difficulty}</span></Chip>
        <Chip tone="violet">{rep.episode.agent_label}</Chip>
      </>}
      <div className="ml-auto flex items-center gap-2">
        <select aria-label="Saved episode reports" value={selectedReportId}
          onChange={e => { const id = e.target.value; setSelectedReportId(id); load(id || undefined) }}
          className="neon max-w-[270px] !py-1.5 text-[12px]">
          <option value="">Latest saved report</option>
          {savedReports.map(row => <option key={row.report_id} value={row.report_id}>
            Episode {row.episode} · {row.difficulty} · {row.success ? 'Success' : 'Partial'} · {row.finished_at}
          </option>)}
        </select>
        {rep?.available && <span className="text-[11.5px] text-slate-400">{rep.source} · {rep.episode.persisted ? 'saved' : 'not saved'}</span>}
        {rep?.available && <button className="btn-neon !py-1.5 !text-[13px]" onClick={() => o.say(rep.summary.speech, rep.summary.success ? 'CELEBRATING' : 'EXPLAINING')}><Volume2 size={15} /> Listen to summary</button>}
        <button className="btn-neon !py-1.5 !text-[13px]" onClick={() => load(selectedReportId || undefined)} disabled={loading}><RefreshCw size={15} className={loading ? 'animate-spin' : ''} /> Refresh</button>
      </div>
    </Item>
  )

  if (err) return <Stagger className="frame min-h-full min-w-[1100px] p-4 flex flex-col gap-4">{header}<Panel><Empty>Could not load the report: {err}</Empty></Panel></Stagger>
  if (!rep) return <div className="frame min-h-full grid place-items-center text-slate-400 font-display">Generating report…</div>
  if (!rep.available) {
    return (
      <Stagger className="frame min-h-full min-w-[1100px] p-4 flex flex-col gap-4">
        {header}
        <Item><Panel tone="cyan">
          <div className="py-10 flex flex-col items-center text-center gap-3">
            <FileBarChart2 size={44} className="text-cyan/70" />
            <div className="font-display font-bold text-[20px]">No finished episode yet</div>
            <div className="text-[13.5px] text-slate-400 max-w-md">{rep.message} The report is built from recorded episode data only — nothing is estimated.</div>
            <button className="btn-primary px-6 py-2.5 text-[15px] mt-2" onClick={() => nav('/simulation/3d')}><Play size={17} /> Open the 3D simulation</button>
          </div>
        </Panel></Item>
      </Stagger>
    )
  }

  const ep = rep.episode, k = rep.kpis
  const by = (s: string) => rep.observations.filter(x => x.section === s)
  const recs = (s: string) => rep.recommendations.filter(x => x.section === s)
  const crit = rep.observations.filter(x => x.severity === 'critical').length
  const evCounts = Object.entries(ep.events).filter(([t]) => !['episode_start', 'episode_end'].includes(t)).sort((a, b) => b[1] - a[1])
  const maxEv = evCounts[0]?.[1] ?? 1
  const hist = rep.history.map(h => ({ ...h, ok: h.success ? h.team_reward : null }))
  const evalRows = rep.evaluation?.rows ?? []
  const tr = rep.training
  const g = rep.guided
  const episodeChild = !!ep.policy && (ep.policy.runtime_weights === 'online_child' || ep.policy.online_child)
  const episodeRobots = ep.policy?.num_robots ?? ep.num_robots ?? rep.overview.robots

  return (
    <Stagger className="frame min-h-full min-w-[1100px] p-4 flex flex-col gap-4">
      {header}

      {/* 1 · executive summary */}
      <Item className="grid gap-4" style={{ gridTemplateColumns: 'minmax(0,1fr) 300px' }}>
        <Panel title="Executive Summary" icon={<Sparkles size={18} />} tone={ep.success ? 'green' : crit ? undefined : 'cyan'} right={<Listen text={rep.summary.text} />}>
          <div className="flex items-start gap-3">
            <span className={`shrink-0 mt-0.5 font-display font-extrabold text-[12px] tracking-wider px-2.5 py-1 rounded-md border ${ep.success ? 'text-emerald border-emerald/60 bg-emerald/10' : 'text-amber border-amber/60 bg-amber/10'}`}>{ep.success ? 'MISSION SUCCESS' : 'PARTIAL RESULT'}</span>
            <p className="text-[14.5px] leading-relaxed text-slate-100">{rep.summary.text}</p>
          </div>
          <div className="grid grid-cols-6 gap-2.5 mt-4">
            <Kpi label="Delivered" icon={<Target size={14} />} color="#28e8a1" value={<Num value={k.delivery_rate != null ? 100 * k.delivery_rate : null} format={v => `${v.toFixed(0)}%`} />} sub={`${ep.packages_delivered} of ${ep.packages_total} packages`} />
            <Kpi label="Team reward" icon={<TrendingUp size={14} />} color="#ffb648" value={<Num value={k.team_reward} format={sign} />} sub="raw env reward" />
            <Kpi label="Steps used" icon={<Clock size={14} />} color="#18e7ff" value={<Num value={k.steps} format={v => v.toFixed(0)} />} sub={`of ${k.max_steps} (${pct(k.step_share)})`} />
            <Kpi label="Robots finished" icon={<Bot size={14} />} color="#3478ff" value={`${k.robots_finished}/${k.robots}`} sub="completed their package queues" />
            <Kpi label="Energy / delivery" icon={<BatteryCharging size={14} />} color="#c45cff" value={k.energy_per_delivery == null ? '—' : `${k.energy_per_delivery.toFixed(1)} units`} sub={`${k.energy_consumed.toFixed(1)} units consumed`} />
            <Kpi label="Collisions" icon={<ShieldAlert size={14} />} color={k.collisions ? '#ff4d70' : '#28e8a1'} value={String(k.collisions)} sub={`${k.robots_finished}/${k.robots} robots finished`} />
          </div>
        </Panel>
        <Panel title="Simulation Overview" icon={<Gauge size={18} />}>
          <div className="flex justify-center"><Ring value={k.delivery_rate} color={ep.success ? '#28e8a1' : '#18e7ff'} label="tasks completed" /></div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[12px] mt-3">
            {[['Policy', rep.overview.agent], ['Difficulty', rep.overview.difficulty], ['Seed', String(rep.overview.seed)], ['Robots', String(rep.overview.robots)],
              ['Online RL', rep.overview.online_learning ? 'on' : 'off'], ['Adaptive', rep.overview.adaptive_difficulty ? 'on' : 'off'], ['Step limit', String(rep.overview.max_steps)], ['Wall time', `${rep.overview.wall_seconds}s`]].map(([l, v]) => (
              <div key={l} className="flex justify-between border-b border-blue/10 py-0.5"><span className="text-slate-400">{l}</span><span className="text-slate-100 capitalize text-right truncate ml-2">{v}</span></div>
            ))}
          </div>
        </Panel>
      </Item>

      {/* 1b · policy identity, telemetry and registry evidence */}
      <Item className="grid gap-4" style={{ gridTemplateColumns: 'minmax(0,1fr) minmax(0,1.3fr)' }}>
        <Panel title="Policy identity" icon={<Bot size={18} />} right={<span className="text-[11px] text-slate-400">recorded at episode start</span>}>
          <PolicyIdentity p={ep.policy} fallback={ep.agent_label} />
          {ep.telemetry && (ep.telemetry.hrl || ep.telemetry.ensemble) && <div className="mt-3"><div className="text-[11px] text-slate-400 mb-1">Recorded policy telemetry</div><TelemetryView t={ep.telemetry} /></div>}
          {!ep.telemetry && ep.policy && (ep.policy.family === 'hrl' || ep.policy.family === 'ensemble') && <div className="text-[11px] text-slate-500 mt-2">HRL option / ensemble vote telemetry is streamed live per tick and is not stored in the episode report.</div>}
        </Panel>
        <Panel title="Registry evaluations" icon={<ListChecks size={18} />} right={<span className="text-[11px] text-slate-400">GET /policies · SHA-256-bound reports only · solo and paired kept separate</span>}>
          {policiesError ? <Empty>Could not load policies: {policiesError}</Empty> : <RegistryEvidence policies={policies} difficulty={ep.difficulty} agent={ep.agent} robots={episodeRobots} />}
        </Panel>
      </Item>

      {/* 2 · robots + measured policy activity */}
      <Item className="grid gap-4" style={{ gridTemplateColumns: 'minmax(0,1.25fr) minmax(0,1fr)' }}>
        <Panel title="Robot Performance" icon={<Bot size={18} />} right={<Listen text={by('failures').map(x => x.text).join(' ')} />}>
          <div className="grid grid-cols-2 gap-3">{ep.robots.map(r => <RobotCard key={r.id} r={r} />)}</div>
          {by('failures').length > 0 && <div className="mt-3"><Insights items={by('failures')} /></div>}
        </Panel>
        <Panel title="Policy Activity" icon={<Navigation size={18} />} right={<Listen text={by('navigation').map(x => x.text).join(' ')} />}>
          <div className="text-[11.5px] text-slate-400 mb-1">Observed actions chosen by the selected reinforcement-learning policy</div>
          <ResponsiveContainer width="100%" height={230}>
            <BarChart data={ep.robots.map(r => ({ name: `Robot ${r.id.slice(-1)}`, moves: r.moves, waits: r.waits, charging: r.charge_steps }))}
              margin={{ top: 6, right: 6, left: -18, bottom: 0 }} barGap={3}>
              <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
              <XAxis dataKey="name" {...axis} />
              <YAxis {...axis} allowDecimals={false} />
              <Tooltip contentStyle={tip} cursor={{ fill: 'rgba(52,120,255,.1)' }} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="moves" name="Moves" fill="#18e7ff" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="waits" name="Waits" fill="#7b8bb5" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="charging" name="Charging" fill="#28e8a1" radius={[4, 4, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
          <div className="grid grid-cols-2 gap-2 mt-2">
            {ep.robots.map(r => <div key={r.id} className="rounded-lg bg-white/[.03] border border-blue/20 p-2 text-[11.5px]">
              <div className="font-display font-bold text-slate-200">Robot {r.id.slice(-1)}</div>
              <div className="text-slate-400 mt-1">Longest stationary streak: <b className="text-white">{r.longest_stall}</b> steps</div>
              <div className="text-slate-400">Invalid actions: <b className="text-white">{r.invalid_actions}</b></div>
            </div>)}
          </div>
          <Insights items={by('navigation')} />
        </Panel>
      </Item>

      {/* 3 · tasks + obstacles */}
      <Item className="grid gap-4" style={{ gridTemplateColumns: 'minmax(0,1fr) minmax(0,1fr)' }}>
        <Panel title="Tasks & Completion" icon={<ListChecks size={18} />} right={<Listen text={by('tasks').map(x => x.text).join(' ')} />}>
          <table className="w-full text-[12.5px]">
            <thead><tr className="text-slate-400 text-left"><th className="font-normal pb-1.5">Package</th><th className="font-normal">Robot</th><th className="font-normal">Route</th><th className="font-normal">Deadline</th><th className="font-normal text-right">Status</th></tr></thead>
            <tbody>
              {ep.packages.map(p => {
                const ok = p.state === 'delivered'
                const c = ok ? (p.overdue ? '#ffb648' : '#28e8a1') : p.state === 'carried' ? '#18e7ff' : '#ff4d70'
                return (
                  <tr key={p.id} className="border-t border-blue/10">
                    <td className="py-1.5 font-display font-bold">{p.id}</td>
                    <td style={{ color: ROBOT_COLORS[p.robot_id]?.main }}>{ROBOT_COLORS[p.robot_id]?.label}</td>
                    <td className="text-slate-300">{p.pickup} → {p.delivery}</td>
                    <td className="text-slate-300">step {p.deadline}{p.overdue && <span className="text-amber"> · overdue</span>}</td>
                    <td className="text-right"><span className="inline-flex items-center gap-1 font-display font-bold" style={{ color: c }}>
                      {ok ? <CheckCircle2 size={13} /> : <XCircle size={13} />}{ok ? (p.overdue ? 'Delivered late' : 'Delivered') : p.state === 'carried' ? 'In transit' : 'Not picked up'}</span></td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <div className="mt-3"><Insights items={by('tasks')} /></div>
        </Panel>
        <Panel title="Obstacles & Recovery" icon={<AlertTriangle size={18} />}>
          {evCounts.length ? (
            <div className="flex flex-col gap-1.5">
              {evCounts.map(([t, n]) => (
                <div key={t} className="flex items-center gap-3 text-[12.5px]">
                  <span className="w-36 truncate text-slate-300 capitalize">{t.replace(/_/g, ' ')}</span>
                  <div className="flex-1 h-2.5 rounded-full bg-white/5 overflow-hidden"><motion.div initial={{ width: 0 }} animate={{ width: `${(100 * n) / maxEv}%` }} transition={{ duration: 0.8 }} className="h-full rounded-full" style={{ background: EVENT_COLOR[t] ?? '#7b8bb5', boxShadow: `0 0 8px ${EVENT_COLOR[t] ?? '#7b8bb5'}` }} /></div>
                  <b className="w-6 text-right">{n}</b>
                </div>
              ))}
            </div>
          ) : <Empty>No events were recorded in this episode.</Empty>}
          <div className="mt-3"><Insights items={by('obstacles')} /></div>
          <div className="text-[11px] text-slate-400 mt-3 mb-1">Timeline (notable events)</div>
          <div className="max-h-[150px] overflow-auto scroll-thin pr-1 flex flex-col gap-1">
            {ep.timeline.filter(t => t.type !== 'event_cleared').map((t, i) => (
              <div key={i} className="flex gap-2 text-[12px]"><span className="text-slate-500 w-14 shrink-0 font-mono">step {t.step}</span>
                <span className="w-2 h-2 rounded-full mt-1.5 shrink-0" style={{ background: EVENT_COLOR[t.type] ?? '#7b8bb5' }} />
                <span className="text-slate-200">{t.message.replace(/\brobot_(\d)/g, 'Robot #$1').replace(/Robot 0(\d)/g, 'Robot #$1')}</span></div>
            ))}
          </div>
        </Panel>
      </Item>

      {/* 4 · RL performance + reward/episode statistics */}
      <Item className="grid gap-4" style={{ gridTemplateColumns: 'minmax(0,1fr) minmax(0,1fr)' }}>
        <Panel title="Reinforcement Learning Performance" icon={<TrendingUp size={18} />} right={<Listen text={by('rl').map(x => x.text).join(' ')} />}>
          {g && (
            <div className="rounded-lg border p-2.5 mb-3" style={{ borderColor: `${ALGO_COLORS.expected_sarsa_guided}66`, background: `${ALGO_COLORS.expected_sarsa_guided}0d` }}>
              <div className="text-[11px] font-display font-bold uppercase tracking-wider mb-1" style={{ color: ALGO_COLORS.expected_sarsa_guided }}>
                Certified guided baseline (paired) · {g.encoder ?? '—'} · {g.checkpoint_id ?? 'unavailable'}
                {g.episode_used_guided && <span className="ml-1.5 text-[10px] text-cyan border border-cyan/50 rounded px-1 normal-case">LIVE</span>}
              </div>
              {g.available && g.level ? (
                <div className="text-[12.5px] text-slate-200">
                  {g.evaluation_kind === 'final_holdout' ? 'Final held-out' : 'Development'} evaluation, {g.difficulty} ({g.episodes_per_level} seeds from {g.seed_start}):
                  team <b>{g.level.team_count}/{g.level.n}</b> ({pct(g.level.team, 1)}) · Robot 1 <b>{g.level.robot_1_count}/{g.level.n}</b> · Robot 2 <b>{g.level.robot_2_count}/{g.level.n}</b>
                  {g.level.team_ci95 && <span className="text-slate-400"> · team 95% CI {(100 * g.level.team_ci95[0]).toFixed(1)}–{(100 * g.level.team_ci95[1]).toFixed(1)}%</span>}
                </div>
              ) : <div className="text-[12px] text-slate-400">{g.reason ?? 'No guided evaluation for this level.'}</div>}
              {g.episode_used_guided && g.episode_matches_active_checkpoint === true && !episodeChild && ep.policy?.runtime_weights === 'frozen_checkpoint' && <div className="text-[11px] text-emerald mt-1">This episode used the active checkpoint's exact Q-table files (SHA-256 match).</div>}
              {g.episode_used_guided && g.episode_matches_active_checkpoint === true && episodeChild && ep.policy && <div className="text-[11px] text-amber mt-1">This episode ran an {onlineChildText(ep.policy)}; the parent files match the active checkpoint, the runtime weights are the child's.</div>}
              {g.episode_matches_active_checkpoint === false && <div className="text-[11px] text-danger mt-1">This episode used different Q-table files than the active checkpoint.</div>}
              {!g.episode_used_guided && <div className="text-[11px] text-slate-500 mt-1">This episode ran a different policy ({ep.agent_label}); the guided numbers are shown for reference only.</div>}
            </div>
          )}
          <div className="text-[11px] font-display font-bold uppercase tracking-wider text-cyan/80 mb-1">Legacy se-1.3 fixed-seed evaluation · {rep.evaluation?.suite ?? '—'} · {rep.evaluation?.difficulty} · greedy</div>
          {evalRows.length ? (
            <table className="w-full text-[12.5px]">
              <thead><tr className="text-slate-400 text-left"><th className="font-normal pb-1">Policy</th><th className="font-normal text-right">Team success</th><th className="font-normal text-right">Robot success</th><th className="font-normal text-right">Avg reward</th><th className="font-normal text-right">Avg deliveries</th></tr></thead>
              <tbody>
                {evalRows.map(r => {
                  const live = r.agent === ep.agent
                  return (
                    <tr key={r.agent} className={`border-t border-blue/10 ${live ? 'bg-cyan/[.07]' : ''}`}>
                      <td className="py-1.5 font-display font-bold" style={{ color: ALGO_COLORS[r.agent] }}>{r.label}{live && <span className="ml-1.5 text-[10px] text-cyan border border-cyan/50 rounded px-1">LIVE</span>}{rep.evaluation?.best?.agent === r.agent && <span title="best among legacy se-1.3 policies" className="ml-1.5 text-[10px] text-emerald border border-emerald/50 rounded px-1">BEST</span>}</td>
                      <td className="text-right">{pct(r.success_rate, 1)}</td><td className="text-right">{pct(r.robot_success_rate, 1)}</td>
                      <td className="text-right">{r.avg_reward.toFixed(1)}</td><td className="text-right">{r.avg_deliveries.toFixed(2)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          ) : <Empty>No evaluation results file.</Empty>}
          {tr && (
            <>
              <div className="text-[11px] font-display font-bold uppercase tracking-wider text-cyan/80 mt-3 mb-1">Legacy se-1.3 training · {tr.episodes?.toLocaleString()} episodes on {tr.difficulty} · ε-greedy, shaped reward</div>
              <div className="grid grid-cols-3 gap-2">
                {Object.entries(tr.agents).map(([id, a]) => (
                  <div key={id} className="rounded-lg border border-blue/20 bg-white/[.03] p-2 text-[11.5px]">
                    <div className="font-display font-bold" style={{ color: ALGO_COLORS[id] }}>{a.label}</div>
                    <div className="text-slate-400">success {pct(a.first.success_rate)} → <b className="text-white">{pct(a.last.success_rate, 1)}</b></div>
                    <div className="text-slate-400">reward {a.first.avg_reward.toFixed(0)} → <b className="text-white">{a.last.avg_reward.toFixed(0)}</b></div>
                  </div>
                ))}
              </div>
              <div className="text-[10.5px] text-slate-500 mt-1">Training curves use exploration and reward shaping, so they are not directly comparable with evaluation or live numbers.</div>
            </>
          )}
          <div className="mt-3"><Insights items={by('rl')} /></div>
        </Panel>
        <Panel title="Reward & Episode Statistics" icon={<FileBarChart2 size={18} />} right={<span className="text-[11px] text-slate-400">live session · {rep.history.length} recorded episode{rep.history.length === 1 ? '' : 's'}</span>}>
          {hist.length > 1 ? (
            <ResponsiveContainer width="100%" height={200}>
              <ComposedChart data={hist} margin={{ top: 8, right: 8, left: -14, bottom: 0 }}>
                <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
                <XAxis dataKey="episode" {...axis} />
                <YAxis {...axis} />
                <Tooltip contentStyle={tip} labelFormatter={v => `Episode ${v}`} />
                <Line dataKey="team_reward" name="Team reward" stroke="#18e7ff" strokeWidth={2.4} dot={{ r: 3, fill: '#18e7ff' }} isAnimationActive={false} style={{ filter: 'drop-shadow(0 0 6px #18e7ff)' }} />
                <Scatter dataKey="ok" name="Team success" fill="#28e8a1" isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
          ) : <Empty>The reward trend appears after two finished episodes.</Empty>}
          <div className="grid grid-cols-4 gap-2 mt-2">
            {[['Episodes', String(rep.session.episodes)], ['Team success', pct(rep.session.success_rate, 1)], ['Avg reward', rep.session.avg_reward == null ? '—' : rep.session.avg_reward.toFixed(1)], ['Deliveries', String(rep.session.deliveries)]].map(([l, v]) => (
              <div key={l} className="rounded-lg bg-white/[.04] border border-blue/20 p-2 text-center"><div className="text-[10.5px] text-slate-400">{l}</div><div className="font-display font-bold text-[16px]">{v}</div></div>
            ))}
          </div>
        </Panel>
      </Item>

      {/* 5 · observations + recommendations */}
      <Item className="grid gap-4" style={{ gridTemplateColumns: 'minmax(0,1.2fr) minmax(0,1fr)' }}>
        <Panel title="Important Observations" icon={<Info size={18} />} right={<Listen text={rep.observations.map(x => x.text).join(' ')} />}>
          <Insights items={rep.observations} />
          <div className="text-[10.5px] text-slate-500 mt-2.5">Observation = measured fact. Conclusion = interpretation of those facts.</div>
        </Panel>
        <Panel title="Actionable Recommendations" icon={<Lightbulb size={18} />} tone="amber" right={<Listen text={rep.recommendations.map(x => x.text).join(' ')} />}>
          {rep.recommendations.length ? (
            <ol className="flex flex-col gap-2.5">
              {rep.recommendations.map((r, i) => (
                <li key={i} className="flex gap-2.5">
                  <span className="shrink-0 w-6 h-6 rounded-md grid place-items-center font-display font-bold text-[12px] text-amber border border-amber/50 bg-amber/10">{i + 1}</span>
                  <div><div className="text-[13px] text-slate-100">{r.text}</div><div className="text-[11.5px] text-slate-400 mt-0.5">Evidence: {r.evidence}</div></div>
                </li>
              ))}
            </ol>
          ) : <div className="text-[12.5px] text-slate-400">No changes recommended from this episode's data.</div>}
          {recs('rl').length === 0 && rep.evaluation?.best && rep.evaluation.best.agent === ep.agent && <div className="text-[11.5px] text-emerald mt-3">The live policy is already the best performer in the legacy se-1.3 fixed-seed evaluation.</div>}
        </Panel>
      </Item>
    </Stagger>
  )
}
