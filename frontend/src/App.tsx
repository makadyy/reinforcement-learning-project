import { NavLink, Route, Routes } from 'react-router-dom'
import { Activity, Bot, Boxes, BrainCircuit, Gauge, Info, LayoutDashboard, LineChart, Map, Mic, Settings, Trophy, X } from 'lucide-react'
import { fmt, pct, useSim } from './stores/sim'
import Dashboard from './pages/Dashboard'
import SimulationPage from './pages/Simulation'
import TrainingPage from './pages/Training'
import { AboutPage, AlgorithmsPage, SettingsPage, VoicePage } from './pages/Other'

const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/simulation', label: 'Simulation 3D', icon: Boxes },
  { to: '/2d', label: '2D Simulation', icon: Map },
  { to: '/training', label: 'Training', icon: BrainCircuit },
  { to: '/analytics', label: 'Analytics', icon: LineChart },
  { to: '/voice', label: 'Voice Control', icon: Mic },
  { to: '/algorithms', label: 'Algorithms', icon: Trophy },
  { to: '/settings', label: 'Settings', icon: Settings },
  { to: '/about', label: 'About', icon: Info },
]

function Sidebar() {
  const { config, configure } = useSim()
  const diff = config?.difficulty ?? 'easy'
  return (
    <aside className="w-[212px] shrink-0 flex flex-col gap-4 p-4 border-r border-blue/20 bg-bg2/70 backdrop-blur">
      <div className="flex items-center gap-2.5 px-1 pt-1">
        <div className="relative w-10 h-10 rounded-xl grid place-items-center bg-gradient-to-br from-cyan/30 to-violet/40 border border-cyan/50 shadow-[0_0_18px_rgba(25,229,255,.35)]">
          <Bot size={22} className="text-cyan" />
        </div>
        <div>
          <div className="font-display font-extrabold tracking-wider text-[19px] text-glow leading-none">OMNISTOCK</div>
          <div className="text-[10px] text-slate-400 mt-1 tracking-wide">AI Warehouse Robotics</div>
        </div>
      </div>
      <nav className="flex flex-col gap-1 mt-2">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink key={to} to={to} end
            className={({ isActive }) => `flex items-center gap-3 px-3 py-2.5 rounded-xl text-[14px] font-display font-semibold transition-all ${
              isActive ? 'bg-gradient-to-r from-blue/35 to-violet/20 text-white border border-cyan/40 shadow-[0_0_16px_rgba(52,120,255,.35)]'
                       : 'text-slate-300 hover:bg-white/5 border border-transparent'}`}>
            <Icon size={18} />{label}
          </NavLink>
        ))}
      </nav>
      <div className="mt-auto panel p-3">
        <div className="text-[12px] text-slate-400 font-display mb-2 flex items-center gap-1.5"><Gauge size={14} /> Environment Mode</div>
        <div className="grid grid-cols-3 gap-1">
          {['easy', 'medium', 'hard'].map(d => (
            <button key={d} onClick={() => configure({ difficulty: d })}
              className={`text-[11px] py-1.5 rounded-lg font-display font-bold capitalize border ${
                diff === d ? 'bg-blue/40 border-cyan text-white' : 'border-blue/30 text-slate-400 hover:text-white'}`}>{d}</button>
          ))}
        </div>
        <div className="text-[10px] text-slate-500 mt-2 leading-snug">Applies from the next episode.{config?.adaptive_difficulty ? ' Adaptive difficulty is on.' : ''}</div>
      </div>
    </aside>
  )
}

function Header() {
  const { connected, status, episode, snapshot, session } = useSim()
  return (
    <header className="flex items-center gap-3 px-5 py-3 border-b border-blue/20">
      <div>
        <h1 className="font-display font-extrabold text-[22px] leading-none tracking-wide">
          OMNI<span className="text-cyan text-glow">STOCK</span> <span className="text-slate-400 font-semibold text-[15px]">Command Center</span>
        </h1>
        <div className="text-[11px] text-slate-400 mt-1">Multi-robot warehouse · Tabular RL · Digital twin</div>
      </div>
      <div className="ml-auto flex items-center gap-2.5 flex-wrap justify-end">
        <span className="chip">
          <span className={`w-2.5 h-2.5 rounded-full ${connected ? 'bg-emerald pulse-dot' : 'bg-danger'}`} />
          {connected ? 'System Online' : 'Backend Offline'}
        </span>
        <span className="chip"><Activity size={14} className="text-cyan" /> {status === 'running' ? 'Running' : status === 'paused' ? 'Paused' : 'Idle'}</span>
        <span className="chip">Episode <b className="text-cyan">{episode || '—'}</b> · Step <b className="text-cyan">{snapshot ? `${snapshot.step}/${snapshot.max_steps}` : '—'}</b></span>
        <span className="chip">Success Rate <b className="text-emerald">{pct(session?.success_rate)}</b></span>
        <span className="chip">Avg Reward <b className="text-amber">{fmt(session?.avg_reward)}</b></span>
      </div>
    </header>
  )
}

function ErrorToast() {
  const { error, clearError } = useSim()
  if (!error) return null
  return (
    <div className="fixed bottom-5 right-5 z-50 panel px-4 py-3 flex items-center gap-3 max-w-md">
      <span className="text-danger font-bold">!</span><span className="text-sm">{error}</span>
      <button onClick={clearError} className="ml-2 text-slate-400 hover:text-white"><X size={16} /></button>
    </div>
  )
}

export default function App() {
  return (
    <div className="h-full flex">
      <Sidebar />
      <div className="flex-1 min-w-0 flex flex-col">
        <Header />
        <main className="flex-1 min-h-0 overflow-auto scroll-thin p-4">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/simulation" element={<SimulationPage mode="3d" />} />
            <Route path="/2d" element={<SimulationPage mode="2d" />} />
            <Route path="/training" element={<TrainingPage />} />
            <Route path="/analytics" element={<TrainingPage analytics />} />
            <Route path="/voice" element={<VoicePage />} />
            <Route path="/algorithms" element={<AlgorithmsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/about" element={<AboutPage />} />
          </Routes>
        </main>
      </div>
      <ErrorToast />
    </div>
  )
}
