import { fmt, pct, ROBOT_COLORS, useSim } from '../stores/sim'
import { EventLog, GridMap, MapLegend, Panel, RobotInspector, SimControls, WarehouseView } from '../components/widgets'

function Metrics() {
  const { snapshot, session } = useSim()
  const rows: [string, string, string][] = [
    ['Total Reward', fmt(snapshot?.team_reward), 'current episode'],
    ['Steps', snapshot ? `${snapshot.step} / ${snapshot.max_steps}` : '—', 'current episode'],
    ['Success Rate', pct(session?.success_rate), `live session · ${session?.episodes ?? 0} ep`],
    ['Avg Reward', fmt(session?.avg_reward), 'live session'],
  ]
  return (
    <Panel title="Episode Metrics">
      <div className="grid grid-cols-2 gap-2">
        {rows.map(([l, v, s]) => (
          <div key={l} className="rounded-lg p-2.5 bg-white/[.04] border border-blue/20">
            <div className="text-[11px] text-slate-400">{l}</div>
            <div className="font-display font-extrabold text-[20px] text-cyan">{v}</div>
            <div className="text-[10px] text-slate-500">{s}</div>
          </div>
        ))}
      </div>
      <div className="mt-3 flex flex-col gap-1.5 text-[12px]">
        {snapshot?.packages.map(p => (
          <div key={p.id} className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full" style={{ background: ROBOT_COLORS[p.robot_id]?.main }} />
            <span className="font-semibold">{p.id}</span><span className="text-slate-400">{p.pickup} → {p.delivery}</span>
            <span className={`ml-auto capitalize ${p.state === 'delivered' ? 'text-emerald' : p.overdue ? 'text-danger' : 'text-slate-300'}`}>{p.state}{p.overdue ? ' · late' : ''}</span>
          </div>
        ))}
      </div>
    </Panel>
  )
}

export default function SimulationPage({ mode }: { mode: '3d' | '2d' }) {
  const { layout, snapshot } = useSim()
  return (
    <div className="grid gap-3 min-w-[1000px]" style={{ gridTemplateColumns: 'minmax(0,1fr) 300px' }}>
      {mode === '3d' ? <WarehouseView height="calc(100vh - 120px)" title="Simulation 3D" /> : (
        <Panel title="2D Simulation · top-down grid" className="items-center">
          <div className="w-full max-w-[min(100%,calc(100vh-190px))]">
            {layout && <GridMap layout={layout} snapshot={snapshot} size={600} showLabels />}
            <MapLegend />
          </div>
        </Panel>
      )}
      <div className="flex flex-col gap-3">
        <SimControls />
        <Metrics />
        <RobotInspector />
        <EventLog height={180} />
      </div>
    </div>
  )
}
