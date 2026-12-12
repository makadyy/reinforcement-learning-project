import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion } from 'motion/react'
import { Box, Network, Play, Star, Target, Trophy } from 'lucide-react'
import { fmt, pct, ROBOT_COLORS, useSim } from '../stores/sim'
import { useOmni } from '../stores/omni'
import { Warehouse3D } from '../scenes/warehouse/Warehouse3D'
import { OmniCanvas } from '../three/OmniModel'
import { BatteryBar, KpiCard, SpeechBubble, statusPhrase, evKey, EVENT_COLOR } from '../components/hud'
import { AlgoBars, ALGO_COLORS, ALGO_LABELS } from '../components/charts'
import { Chip, Dot, Item, Num, Panel, Stagger, ago } from '../components/ui'
import { liveMatch } from '../api/client'

function useNow(ms = 1000) {
  const [n, setN] = useState(() => new Date())
  useEffect(() => { const t = window.setInterval(() => setN(new Date()), ms); return () => window.clearInterval(t) }, [ms])
  return n
}

export function TopChips() {
  const { connected, episode, snapshot, session } = useSim()
  return (
    <div className="flex items-center justify-end gap-2.5 flex-wrap">
      <Chip tone={connected ? 'green' : 'red'}><Dot color={connected ? '#28e8a1' : '#ff4d70'} pulse={connected} /><span className={connected ? 'text-emerald' : 'text-danger'}>{connected ? 'System Online' : 'Backend Offline'}</span></Chip>
      <Chip>Episode: <b>{episode || '—'}</b><span className="text-slate-400 ml-2">Step:</span> <b>{snapshot?.step ?? '—'}</b></Chip>
      <Chip tone="amber"><Trophy size={16} className="text-amber" />Success Rate <Num value={session?.success_rate != null ? session.success_rate * 100 : null} format={v => `${v.toFixed(1)}%`} className="font-bold" /></Chip>
      <Chip tone="amber"><Star size={16} className="text-amber fill-amber" /><span className="text-[13px]">Avg Reward</span> <Num value={session?.avg_reward} format={v => `${v >= 0 ? '+' : ''}${v.toFixed(1)}`} className="text-amber font-bold" /></Chip>
    </div>
  )
}

function Hero() {
  const [ready, setReady] = useState(false)
  const { layout, snapshot, trails, config, selectedRobot, selectRobot, session } = useSim()
  const omni = useOmni()
  const active = snapshot?.robots.filter(r => r.status === 'active').length
  const total = snapshot?.robots.length ?? config?.num_robots ?? 2
  return (
    <div className="frame relative overflow-hidden" style={{ height: 'clamp(470px, calc(100vh - 290px), 640px)' }}>
      <div className="absolute inset-0">
        {layout && <Warehouse3D layout={layout} snapshot={snapshot} trails={trails} speed={config?.speed ?? 4} view="hero" resetKey={0}
          zoomCmd={{ id: 0, factor: 1 }} selected={selectedRobot} onSelect={selectRobot} showLabels={false} onReady={() => setReady(true)} />}
        {!ready && <div className="absolute inset-0 grid place-items-center text-slate-400 font-display"><span className="w-10 h-10 rounded-full border-2 border-cyan/30 border-t-cyan animate-spin" /></div>}
      </div>
      {/* left blend so OMNI reads in front of the warehouse */}
      <div className="absolute inset-y-0 left-0 w-[42%] pointer-events-none bg-gradient-to-r from-[#050b1e] via-[#050b1e]/75 to-transparent" />
      <div className="absolute inset-x-0 top-0 h-36 pointer-events-none bg-gradient-to-b from-[#050b1e]/80 to-transparent" />
      <div className="absolute left-0 bottom-0 w-[340px] h-[88%]"><OmniCanvas state={omni.state} level={omni.level} framing="full" /></div>
      <SpeechBubble text={omni.bubble} className="absolute left-[262px] top-5 w-[300px]" />
      <div className="absolute top-5 right-5 grid grid-cols-3 gap-3 w-[min(760px,58%)]">
        <KpiCard label="Active Robots" icon={<Network size={26} />} color="#3478ff" tone="cyan"
          value={active == null ? '—' : <Num value={active} format={v => v.toFixed(0)} />} sub={<span className="text-slate-300">/{total}</span>} />
        <KpiCard label="Success Rate" icon={<Target size={26} />} color="#28e8a1" tone="green"
          value={<Num value={session?.success_rate != null ? session.success_rate * 100 : null} format={v => `${v.toFixed(1)}%`} />}
          sub={session ? `live session · ${session.episodes} ep` : 'no episodes yet'} />
        <KpiCard label="Deliveries" icon={<Box size={26} />} color="#c45cff" tone="violet"
          value={<Num value={session?.deliveries ?? null} format={v => v.toFixed(0)} />} sub="this session" />
      </div>
    </div>
  )
}

function TrainingProgress() {
  const { results, config, session } = useSim()
  const g = results?.guided_rl
  const meta = g?.checkpoint.meta
  const levels = g?.evaluation?.levels
  const n = g?.evaluation?.episodes_per_level
  const active = config?.agent ? `${ALGO_LABELS[config.agent] ?? config.agent} · ${config.num_robots === 1 ? 'solo' : 'paired'}` : null
  const match = liveMatch(meta ?? null, session?.loaded_policy)
  return (
    <Panel title="Active Policy" className="h-full">
      <div className="flex items-baseline gap-2">
        <span className="font-display font-extrabold text-[18px] leading-none truncate" style={{ color: ALGO_COLORS.expected_sarsa_guided }}>
          {meta ? `Guided Expected SARSA · ${meta.checkpoint_id}` : 'No validated guided checkpoint'}
        </span>
      </div>
      <div className="flex gap-3 mt-2 text-[13px]">
        {(['easy', 'medium', 'hard'] as const).map(l => (
          <span key={l}><span className="text-slate-400 capitalize">{l} </span><b className="font-display">{levels?.[l] ? pct(levels[l].team) : '—'}</b></span>))}
        <span className="text-slate-500 text-[11.5px] self-center">team success</span>
      </div>
      <div className="text-[11.5px] text-slate-400 mt-1.5 truncate">
        {meta ? `${meta.encoder} · ${meta.training_episodes.toLocaleString()} ep · ${n ?? '—'} held-out seeds/level` : (g?.checkpoint.reason ?? 'No guided results')}
        {active && <> · live: <b className="text-slate-200">{active}</b></>}
        {match === true && <span className="text-emerald"> · loaded files ✓</span>}
        {match === false && <span className="text-danger"> · loaded files differ</span>}
        {match === 'online_child' && <span className="text-amber"> · online child ({session?.loaded_policy?.child_updates ?? 0} updates), not the frozen files</span>}
      </div>
    </Panel>
  )
}

function RecentEvents() {
  const { events } = useSim()
  const now = useNow()
  const list = events.filter(e => e.type !== 'episode_start').slice(0, 3)
  return (
    <Panel title="Recent Events" className="h-full">
      {list.length === 0 && <div className="text-[13px] text-slate-500">No events yet — start a simulation.</div>}
      <div className="flex flex-col gap-1.5">
        {list.map(e => (
          <motion.div key={evKey(e)} initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} className="flex items-center gap-2.5 text-[14px]">
            <Dot color={EVENT_COLOR[e.type] ?? '#7b8bb5'} />
            <span className="truncate">{e.robot_id && <b style={{ color: ROBOT_COLORS[e.robot_id]?.main }}>{ROBOT_COLORS[e.robot_id]?.label} </b>}{e.message.replace(/^Robot \d+\s*/i, '').replace(/\brobot_(\d+)/gi, 'Robot #$1')}</span>
            <span className="ml-auto text-slate-400 text-[12.5px] shrink-0">{ago(e.time, now)}</span>
          </motion.div>
        ))}
      </div>
    </Panel>
  )
}

function FleetCard({ id }: { id: string }) {
  const { snapshot } = useSim()
  const r = snapshot?.robots.find(x => x.id === id)
  const look = ROBOT_COLORS[id]
  const ph = r ? statusPhrase(r) : null
  return (
    <Panel className="h-full" style={{ borderColor: `${look.main}66` }}>
      <div className="flex items-center gap-2 mb-2"><Dot color={look.main} /><span className="font-display font-bold text-[17px]">{look.label}</span>
        <span className="ml-auto font-display font-bold text-[14px]" style={{ color: ph?.color ?? '#7b8bb5' }}>{ph?.text ?? 'Not in episode'}</span></div>
      <BatteryBar pct={r ? r.battery_pct : null} />
      <div className="grid grid-cols-3 gap-2 mt-3 text-center">
        {[['Reward', r ? fmt(r.total_reward) : '—'], ['Delivered', r ? String(r.deliveries) : '—'], ['Position', r ? `${r.x},${r.y}` : '—']].map(([l, v]) => (
          <div key={l} className="rounded-lg bg-white/[.04] border border-blue/20 py-1.5"><div className="text-[11px] text-slate-400">{l}</div><div className="font-display font-bold">{v}</div></div>
        ))}
      </div>
    </Panel>
  )
}

export default function Dashboard() {
  const nav = useNavigate()
  const { results } = useSim()
  const ev = results?.evaluation?.evaluation as Record<string, any> | undefined
  return (
    <Stagger className="flex flex-col gap-3.5 min-w-[1100px]">
      <Item><TopChips /></Item>
      <Item><Hero /></Item>
      <Item>
        <div className="grid gap-3.5" style={{ gridTemplateColumns: '1fr 1.45fr 0.75fr', height: 132 }}>
          <TrainingProgress />
          <RecentEvents />
          <button className="btn-primary text-[22px] h-full" onClick={() => nav('/simulation/3d')}><Play size={24} className="fill-white" /> Live Simulation</button>
        </div>
      </Item>
      <Item>
        <div className="grid gap-3.5" style={{ gridTemplateColumns: '1fr 1fr 1.3fr' }}>
          <FleetCard id="robot_1" />
          <FleetCard id="robot_2" />
          <Panel title="Legacy se-1.3 Algorithm Comparison" right={<span className="text-[11px] text-slate-400">legacy eval · 200 seeds · easy</span>}>
            {ev ? <AlgoBars height={150} data={Object.entries(ev).map(([k, v]) => ({ key: k, name: (ALGO_LABELS[k] ?? k).replace('Ensemble ', 'Ens. '), value: +(100 * v.easy.success_rate).toFixed(1) }))} />
              : <div className="text-sm text-slate-400 py-6 text-center">No legacy evaluation results.</div>}
          </Panel>
        </div>
      </Item>
    </Stagger>
  )
}
