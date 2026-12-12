import { useEffect, useState } from 'react'
import { motion } from 'motion/react'
import { Camera, Crosshair, FastForward, Maximize, Mic, MicOff, Minus, Pause, Play, Plus, RotateCcw, SkipForward, Star } from 'lucide-react'
import { useOmni } from '../stores/omni'
import { fmt, ROBOT_COLORS, useSim } from '../stores/sim'
import { Warehouse3D, RobotThumb, type CamView } from '../scenes/warehouse/Warehouse3D'
import { BatteryBar, EventList, GridMap, statusPhrase } from '../components/hud'
import { Chip, Dot, Num } from '../components/ui'
import { PolicyHud } from '../components/policy'

const SPEEDS = [1, 2, 4, 8, 12, 20]

function ToolRail({ view, setView, onReset, zoom }: { view: CamView; setView: (v: CamView) => void; onReset: () => void; zoom: (f: number) => void }) {
  const btn = 'w-11 h-11 rounded-xl grid place-items-center border transition-all'
  const on = 'border-cyan bg-blue/45 text-white shadow-[0_0_14px_rgba(24,231,255,.55)]'
  const off = 'border-blue/40 bg-[rgba(10,18,42,.85)] text-slate-200 hover:border-cyan'
  return (
    <div className="absolute left-3 top-1/2 -translate-y-1/2 z-10 flex flex-col gap-2 p-1.5 rounded-2xl bg-[rgba(6,12,30,.6)] border border-blue/30 backdrop-blur">
      <button className={`${btn} ${view === 'cinematic' ? on : off} font-display font-bold`} onClick={() => setView('cinematic')} title="3D cinematic view">3D</button>
      <button className={`${btn} ${view === 'top' ? on : off} font-display font-bold`} onClick={() => setView('top')} title="Top-down view">2D</button>
      <button className={`${btn} ${view === 'focus' ? on : off}`} onClick={() => setView('focus')} title="Follow selected robot"><Crosshair size={19} /></button>
      <button className={`${btn} ${off}`} onClick={onReset} title="Reset camera"><Camera size={19} /></button>
      <button className={`${btn} ${off}`} onClick={() => zoom(0.78)} title="Zoom in"><Plus size={19} /></button>
      <button className={`${btn} ${off}`} onClick={() => zoom(1.28)} title="Zoom out"><Minus size={19} /></button>
      <button className={`${btn} ${off}`} title="Fullscreen" onClick={() => {
        const el = document.getElementById('sim3d-viewport')
        if (document.fullscreenElement) document.exitFullscreen(); else el?.requestFullscreen?.()
      }}><Maximize size={18} /></button>
    </div>
  )
}

function PlaybackBar() {
  const { status, control, configure, config, snapshot } = useSim()
  const omni = useOmni()
  const running = status === 'running'
  const speed = config?.speed ?? 4
  const next = SPEEDS.find(s => s > speed) ?? SPEEDS[0]
  const prog = snapshot ? snapshot.step / snapshot.max_steps : 0
  const b = 'w-11 h-11 rounded-xl grid place-items-center border border-blue/45 bg-[rgba(12,22,50,.9)] hover:border-cyan hover:shadow-[0_0_12px_rgba(24,231,255,.4)] transition-all disabled:opacity-40'
  return (
    <div className="absolute left-16 right-3 bottom-3 z-10 flex items-center gap-2 px-3 py-2 rounded-2xl bg-[rgba(6,12,30,.72)] border border-blue/35 backdrop-blur">
      {running
        ? <button className={b} onClick={() => control('pause')} title="Pause"><Pause size={20} /></button>
        : <button className={`${b} !border-cyan text-emerald`} onClick={() => omni.startWithVoice(() => control(status === 'paused' ? 'resume' : 'start'))} title={status === 'paused' ? 'Resume' : 'Start'}><Play size={20} /></button>}
      <button className={b} onClick={() => control('step')} disabled={running} title="Single step"><SkipForward size={19} /></button>
      <button className={b} onClick={() => configure({ speed: next })} title="Cycle speed"><FastForward size={19} /></button>
      <span className="chip !py-2 !px-3 font-mono" title="Backend tick rate">{speed}×</span>
      {/* timeline: episode progress; dots = real package deadlines from the snapshot */}
      <div className="relative flex-1 mx-3 h-11 flex items-center">
        <div className="absolute inset-x-0 h-[3px] rounded bg-blue/25" />
        <motion.div className="absolute left-0 h-[3px] rounded bg-cyan shadow-[0_0_10px_#18e7ff]" animate={{ width: `${prog * 100}%` }} transition={{ duration: 0.3 }} />
        {snapshot?.packages.map(p => {
          const x = Math.min(1, p.deadline / snapshot.max_steps)
          const col = (ROBOT_COLORS[p.robot_id] ?? ROBOT_COLORS.robot_1).main
          return <span key={p.id} title={`Package ${p.id} deadline t=${p.deadline} (${p.state})`} className="absolute w-3 h-3 -ml-1.5 rounded-full border-2"
            style={{ left: `${x * 100}%`, borderColor: col, background: p.state === 'delivered' ? col : '#061024', boxShadow: `0 0 8px ${col}` }} />
        })}
        <motion.span className="absolute w-4 h-4 -ml-2 rounded-full bg-white border-2 border-cyan shadow-[0_0_12px_#18e7ff]" animate={{ left: `${prog * 100}%` }} transition={{ duration: 0.3 }} />
      </div>
      <span className="font-mono text-[13px] text-slate-300 w-[86px] text-right">{snapshot ? `${snapshot.step}/${snapshot.max_steps}` : '—'}</span>
      <button className={`${b} text-danger`} onClick={() => control('reset')} title="Reset"><RotateCcw size={18} /></button>
    </div>
  )
}

function Inspector({ flash }: { flash?: boolean }) {
  const { snapshot, selectedRobot, selectRobot } = useSim()
  const r = snapshot?.robots.find(x => x.id === selectedRobot) ?? snapshot?.robots[0]
  const id = r?.id ?? selectedRobot
  const look = ROBOT_COLORS[id] ?? ROBOT_COLORS.robot_1
  const ph = r ? statusPhrase(r) : null
  const ids = snapshot?.robots.map(x => x.id) ?? ['robot_1', 'robot_2']
  return (
    <div className={`panel p-3.5 flex flex-col gap-2 transition-shadow duration-300 ${flash ? 'omni-flash' : ''}`}>
      <div className="flex items-center">
        <h3 className="panel-title">Robot Inspector</h3>
        <div className="ml-auto flex gap-1">
          {ids.map(x => (
            <button key={x} onClick={() => selectRobot(x)} className="text-[11px] font-display font-bold px-2 py-0.5 rounded-md border"
              style={{ borderColor: ROBOT_COLORS[x].main, color: id === x ? '#04112a' : ROBOT_COLORS[x].main, background: id === x ? ROBOT_COLORS[x].main : 'transparent' }}>{ROBOT_COLORS[x].short}</button>
          ))}
        </div>
      </div>
      <div className="h-[118px] rounded-xl border border-blue/30 bg-[radial-gradient(circle_at_50%_70%,rgba(52,120,255,.25),transparent_70%)]">
        <RobotThumb id={id} carrying={r?.carrying} status={r?.status} anim={r?.anim} />
      </div>
      <div className="font-display font-extrabold text-[22px]" style={{ color: '#fff', textShadow: `0 0 12px ${look.main}88` }}>{look.label}</div>
      <BatteryBar pct={r ? r.battery_pct : null} />
      <div className="rounded-xl border border-blue/30 bg-white/[.03] px-3 py-2.5 mt-1">
        <div className="text-[13px] text-slate-300 font-display">Status:</div>
        <div className="font-display font-bold text-[19px] leading-tight" style={{ color: ph?.color ?? '#7b8bb5' }}>{ph?.text ?? 'Not spawned'}</div>
        {r?.task && <div className="text-[12px] text-slate-400 mt-1">{r.task}</div>}
      </div>
      <div className="grid grid-cols-3 gap-1.5 text-center">
        {[['Reward', r ? fmt(r.total_reward) : '—', '#ffb648'], ['Delivered', r ? String(r.deliveries) : '—', '#28e8a1'], ['Action', r?.last_action ?? '—', '#18e7ff']].map(([l, v, c]) => (
          <div key={l} className="rounded-lg bg-white/[.04] border border-blue/20 py-1.5">
            <div className="text-[10.5px] text-slate-400">{l}</div><div className="font-display font-bold text-[13px] truncate px-1" style={{ color: c }}>{v}</div>
          </div>
        ))}
      </div>
    </div>
  )
}

export function SceneLoading() {
  return (
    <div className="absolute inset-0 z-20 grid place-items-center bg-[#050a18]">
      <div className="flex flex-col items-center gap-3 text-slate-300 font-display">
        <span className="w-12 h-12 rounded-full border-2 border-cyan/30 border-t-cyan animate-spin" />Initializing 3D warehouse…
      </div>
    </div>
  )
}

export default function Simulation3D() {
  const { layout, snapshot, trails, config, selectedRobot, selectRobot, status, events, control } = useSim()
  const omni = useOmni()
  const [view, setView] = useState<CamView>('cinematic')
  const [resetKey, setResetKey] = useState(0)
  const [zoomCmd, setZoomCmd] = useState({ id: 0, factor: 1 })
  const [ready, setReady] = useState(false)
  const [flash, setFlash] = useState<string | null>(null)
  // Apply OMNI voice/text commands that target this page (camera, zoom, fullscreen, highlighted panel).
  useEffect(() => {
    const c = omni.uiCmd
    if (!c) return
    if (c.reset_camera) setResetKey(k => k + 1)
    if (c.view) setView(c.view)
    if (c.zoom) setZoomCmd(z => ({ id: z.id + 1, factor: c.zoom === 'in' ? 0.78 : 1.28 }))
    if (c.fullscreen) {
      const el = document.getElementById('sim3d-viewport')
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
      else el?.requestFullscreen?.().catch(() => {})
    }
    if (c.panel) {
      setFlash(c.panel)
      const t = window.setTimeout(() => setFlash(null), 2600)
      return () => window.clearTimeout(t)
    }
  }, [omni.uiCmd?.id]) // eslint-disable-line react-hooks/exhaustive-deps
  const diff = snapshot?.difficulty ?? config?.difficulty ?? '—'
  const team = snapshot?.team_reward ?? null
  return (
    <motion.div initial={{ opacity: 0, scale: 0.985 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.45 }}
      className="frame h-full flex flex-col p-3 gap-3 min-w-[1100px]">
      {/* top status bar */}
      <div className="flex items-center gap-3 px-2 pt-1">
        <h1 className="font-display text-[24px] tracking-wide"><b className="font-extrabold">OMNISTOCK</b> <span className="font-medium text-slate-200">3D Simulation</span></h1>
        <div className="ml-auto flex items-center gap-2.5">
          <Chip tone="green"><Dot color={status === 'running' ? '#28e8a1' : status === 'paused' ? '#ffb648' : '#7b8bb5'} pulse={status === 'running'} />
            <span className={status === 'running' ? 'text-emerald' : status === 'paused' ? 'text-amber' : 'text-slate-300'}>{status === 'running' ? 'Live' : status === 'paused' ? 'Paused' : 'Idle'}</span></Chip>
          <Chip>Step: <Num value={snapshot?.step} format={v => v.toFixed(0)} /></Chip>
          <Chip>Reward: <Num value={team} format={v => `${v >= 0 ? '+' : ''}${v.toFixed(1)}`} /></Chip>
          <button onClick={() => (omni.voiceOn ? omni.stopVoice() : omni.startVoice())} title={omni.voiceNote ?? (omni.heard ? `Heard: “${omni.heard}”` : 'Voice commands')}>
            <Chip tone={omni.voiceOn ? 'green' : 'blue'}>{omni.voiceOn ? <Mic size={16} className="text-cyan animate-pulse" /> : <MicOff size={16} className="text-slate-400" />}
              <span className={omni.voiceOn ? 'text-cyan' : 'text-slate-400'}>{omni.voiceOn ? (omni.heard ? `“${omni.heard.slice(0, 22)}”` : 'Voice on') : omni.voiceNote ? 'Voice unavailable' : 'Voice off'}</span></Chip>
          </button>
          <Chip tone="amber"><Star size={16} className="text-amber fill-amber" /><span className="text-amber capitalize">Difficulty: {diff}</span></Chip>
        </div>
      </div>
      <div className="flex-1 min-h-0 grid gap-3" style={{ gridTemplateColumns: 'minmax(0,1fr) 270px' }}>
        {/* viewport */}
        <div id="sim3d-viewport" className="relative rounded-2xl overflow-hidden border border-blue/40 shadow-[0_0_24px_rgba(52,120,255,.2)] bg-bg">
          {layout ? (
            <Warehouse3D layout={layout} snapshot={snapshot} trails={trails} speed={config?.speed ?? 4} view={view} resetKey={resetKey}
              zoomCmd={zoomCmd} selected={selectedRobot} onSelect={selectRobot} onReady={() => setReady(true)} />
          ) : <div className="h-full grid place-items-center text-slate-400">Connecting to the backend…</div>}
          {!ready && layout && <SceneLoading />}
          <ToolRail view={view} setView={setView} onReset={() => { setView('cinematic'); setResetKey(k => k + 1) }} zoom={f => setZoomCmd(z => ({ id: z.id + 1, factor: f }))} />
          <PlaybackBar />
          {!snapshot && layout && (
            <div className="absolute inset-0 grid place-items-center pointer-events-none">
              <button className="btn-primary pointer-events-auto px-8 py-4 text-[20px]" onClick={() => omni.startWithVoice(() => control('start'))}><Play size={22} /> Start Simulation</button>
            </div>
          )}
          <div className="absolute top-3 right-3 z-10 w-[290px] max-h-[55%] overflow-auto scroll-thin rounded-2xl p-3 bg-[rgba(6,12,30,.78)] border border-blue/35 backdrop-blur">
            <PolicyHud compact />
          </div>
          <div className="absolute top-3 left-3 z-10 flex gap-2 text-[11.5px] text-slate-300">
            <span className="chip !py-1 !px-2.5 !text-[11.5px]"><span className="w-4 h-[3px] rounded bg-cyan" /> confirmed movement trail</span>
          </div>
        </div>
        {/* right HUD column */}
        <div className="flex flex-col gap-3 min-h-0">
          <div className={`panel p-2 aspect-square ${flash === 'minimap' ? 'omni-flash' : ''}`}>
            {layout ? <GridMap layout={layout} snapshot={snapshot} trails={trails} variant="mini" tickMs={Math.round(900 / (config?.speed ?? 4))} selected={selectedRobot} /> : null}
          </div>
          <Inspector flash={flash === 'inspector'} />
          <div className={`panel p-3 flex-1 min-h-[90px] flex flex-col ${flash === 'events' ? 'omni-flash' : ''}`}>
            <h3 className="panel-title !text-[14px] mb-2">Recent Events</h3>
            <div className="overflow-auto scroll-thin flex-1 pr-1"><EventList events={events} limit={12} compact /></div>
          </div>
        </div>
      </div>
    </motion.div>
  )
}
