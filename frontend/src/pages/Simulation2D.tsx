import { Pause, Play, RotateCcw, SkipForward } from 'lucide-react'
import { pct, useSim } from '../stores/sim'
import { useOmni } from '../stores/omni'
import { EventList, GridMap } from '../components/hud'
import { Item, Num, Stagger } from '../components/ui'

/** Standalone 2D simulator (03_simulation_2d.png) — pure SVG/DOM, works without WebGL. */
function Metric({ label, value, color }: { label: string; value: React.ReactNode; color: string }) {
  return (
    <div className="panel px-4 py-3">
      <div className="flex items-center gap-2 text-[15px] text-slate-200 font-display">{label}<span className="w-2 h-2 rounded-full" style={{ background: color, boxShadow: `0 0 8px ${color}` }} /></div>
      <div className="font-display font-extrabold text-[30px] leading-tight" style={{ color, textShadow: `0 0 14px ${color}66` }}>{value}</div>
    </div>
  )
}

export default function Simulation2D() {
  const { layout, snapshot, trails, session, status, control, config, configure, events, selectedRobot, agents } = useSim()
  const omni = useOmni()
  const running = status === 'running'
  return (
    <Stagger className="frame h-full min-h-[760px] min-w-[1100px] p-4 flex flex-col gap-3">
      <Item className="flex items-center gap-3">
        <h1 className="font-display font-bold text-[24px]">2D Simulation</h1>
        <span className="text-[12px] text-slate-400">12 × 12 grid · same backend snapshots as 3D · no WebGL required</span>
        <span className="ml-auto chip capitalize">{snapshot?.difficulty ?? config?.difficulty ?? '—'} · seed {snapshot?.seed ?? '—'}</span>
      </Item>
      <div className="flex-1 min-h-0 grid gap-4" style={{ gridTemplateColumns: '210px minmax(0,1fr) 250px' }}>
        {/* left: metrics + controls */}
        <Item className="flex flex-col gap-3">
          <Metric label="Total Reward" color="#18e7ff" value={<Num value={snapshot?.team_reward} format={v => v.toFixed(1)} />} />
          <Metric label="Steps" color="#28e8a1" value={snapshot ? <><Num value={snapshot.step} format={v => v.toFixed(0)} /> / {snapshot.max_steps}</> : '—'} />
          <Metric label="Success Rate" color="#28e8a1" value={<Num value={session?.success_rate != null ? session.success_rate * 100 : null} format={v => `${v.toFixed(1)}%`} />} />
          <div className="text-[11px] text-slate-500 -mt-1 px-1">Success rate = live session, {session?.episodes ?? 0} episodes ({pct(session?.robot_success_rate)} per robot)</div>
          <div className="panel p-3.5">
            <h3 className="panel-title mb-3">Controls</h3>
            <div className="grid grid-cols-2 gap-2">
              <button className={`btn-neon !py-2.5 ${running ? '' : 'active'}`} disabled={running} onClick={() => omni.startWithVoice(() => control(status === 'paused' ? 'resume' : 'start'))}><Play size={15} /> Play</button>
              <button className="btn-neon !py-2.5" disabled={!running} onClick={() => control('pause')}><Pause size={15} /> Pause</button>
              <button className="btn-neon !py-2.5" disabled={running} onClick={() => control('step')} title="Single step"><SkipForward size={16} /></button>
              <button className="btn-neon !py-2.5" onClick={() => control('reset')}><RotateCcw size={15} /> Reset</button>
            </div>
            <label className="text-[12px] text-slate-400 mt-3 flex justify-between">Speed <b className="text-white">{config?.speed ?? 4} ticks/s</b></label>
            <input type="range" className="neon w-full" min={1} max={20} value={config?.speed ?? 4} onChange={e => configure({ speed: +e.target.value })} />
            <label className="text-[12px] text-slate-400 block mt-2">Policy
              <select className="neon w-full mt-1" value={config?.agent ?? 'ensemble'} onChange={e => configure({ agent: e.target.value })}>
                {agents.map(a => <option key={a.id} value={a.id} disabled={!a.trained}>{a.label}{a.trained ? '' : ' (untrained)'}</option>)}
              </select>
            </label>
          </div>
        </Item>
        {/* center: the grid */}
        <Item className="min-h-0 flex items-center justify-center">
          <div className="h-full aspect-square max-w-full">
            {layout ? <GridMap layout={layout} snapshot={snapshot} trails={trails} tickMs={Math.round(900 / (config?.speed ?? 4))} selected={selectedRobot} />
              : <div className="h-full grid place-items-center text-slate-400">Connecting…</div>}
          </div>
        </Item>
        {/* right: event log */}
        <Item className="panel p-3.5 flex flex-col min-h-0">
          <h3 className="panel-title mb-2.5">Event Log</h3>
          <div className="flex-1 overflow-auto scroll-thin pr-1"><EventList events={events} limit={40} /></div>
          <div className="border-t border-blue/20 mt-2 pt-2 grid grid-cols-2 gap-x-2 gap-y-1 text-[11px] text-slate-300">
            {[['#18e7ff', 'P pickup'], ['#ffd23f', 'D delivery'], ['#28e8a1', 'C charger'], ['#f2a900', 'forklift'], ['#ff4d70', 'blocked'], ['#e8752a', 'rack']].map(([c, l]) => (
              <span key={l} className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: c }} />{l}</span>
            ))}
            <span className="col-span-2 flex items-center gap-1.5"><span className="w-4 h-[3px] bg-cyan rounded" /> confirmed path · <span className="w-4 border-t-2 border-dashed border-cyan/60" /> BFS guide</span>
          </div>
        </Item>
      </div>
    </Stagger>
  )
}
