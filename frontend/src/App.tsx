import { lazy, Suspense } from 'react'
import { NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { motion } from 'motion/react'
import { Boxes, BrainCircuit, ChartNoAxesCombined, Cpu, FileBarChart2, Info, LayoutDashboard, Map, Mic, Settings, X } from 'lucide-react'
import { AmbientBackground } from './components/AmbientBackground'
import { ReportToast, SoundControl } from './components/sound'
import { useSim } from './stores/sim'
import Dashboard from './pages/Dashboard'
import Simulation2D from './pages/Simulation2D'
import { AboutPage, AlgorithmsPage, SettingsPage } from './pages/Other'

// heavy 3D / chart routes are code-split
const Simulation3D = lazy(() => import('./pages/Simulation3D'))
const VoicePage = lazy(() => import('./pages/VoiceWithHmm'))   // protected Voice.tsx + MFCC/GMM-HMM panel
const AnalyticsPage = lazy(() => import('./pages/Analytics'))
const TrainingPage = lazy(() => import('./pages/Training'))
const ReportPage = lazy(() => import('./pages/Report'))

const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/simulation/3d', label: 'Simulation 3D', icon: Boxes },
  { to: '/simulation/2d', label: 'Simulation 2D', icon: Map },
  { to: '/training', label: 'Training', icon: BrainCircuit },
  { to: '/analytics', label: 'Analytics', icon: ChartNoAxesCombined },
  { to: '/report', label: 'Reports', icon: FileBarChart2 },
  { to: '/voice', label: 'Voice Control', icon: Mic },
  { to: '/algorithms', label: 'Algorithms', icon: Cpu },
  { to: '/settings', label: 'Settings', icon: Settings },
  { to: '/about', label: 'About', icon: Info },
]

export function LogoCube({ size = 54 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" style={{ filter: 'drop-shadow(0 0 10px rgba(24,231,255,.8))' }}>
      <g fill="none" stroke="#18e7ff" strokeWidth="3.2" strokeLinejoin="round">
        <path d="M32 5 56 18v28L32 59 8 46V18Z" />
        <path d="M8 18l24 13 24-13M32 31v28" />
        <path d="M20 12l24 13" strokeOpacity=".55" />
      </g>
    </svg>
  )
}

function Sidebar() {
  const { config, configure, connected } = useSim()
  const loc = useLocation()
  const diff = config?.difficulty ?? 'easy'
  const isActive = (to: string) => to === '/' ? loc.pathname === '/' : loc.pathname.startsWith(to)
  return (
    <aside className="w-[226px] shrink-0 flex flex-col gap-2.5 py-4 px-3.5 border-r border-blue/25 bg-[linear-gradient(180deg,rgba(10,20,48,.72),rgba(5,10,26,.82))] backdrop-blur-md shadow-[8px_0_30px_rgba(0,0,0,.35)] overflow-y-auto scroll-thin">
      <div className="flex flex-col items-center text-center gap-1 pb-1.5">
        <LogoCube />
        <div className="font-display font-extrabold tracking-wide text-[22px] leading-none mt-1">OMNISTOCK</div>
        <div className="text-[12px] text-slate-300">Intelligent Warehouse</div>
      </div>
      <nav className="flex flex-col gap-1">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink key={to} to={to} className={`relative flex items-center gap-3 px-3.5 py-2 rounded-xl text-[15px] font-display font-semibold transition-colors ${isActive(to) ? 'text-white' : 'text-slate-300 hover:text-white hover:bg-white/5'}`}>
            {isActive(to) && <motion.span layoutId="nav-active" transition={{ type: 'spring', stiffness: 420, damping: 34 }}
              className="absolute inset-0 rounded-xl bg-gradient-to-r from-[#2f6bff] to-[#1c3e9e]/70 border border-cyan/50 shadow-[0_0_18px_rgba(52,120,255,.55)]" />}
            <Icon size={19} className="relative" /><span className="relative">{label}</span>
          </NavLink>
        ))}
      </nav>
      <div className="mt-auto"><SoundControl /></div>
      <div className="panel p-3">
        <div className="text-[12px] text-slate-300 font-display mb-2 flex items-center gap-2">
          <span className={`w-2 h-2 rounded-full ${connected ? 'bg-emerald pulse-dot' : 'bg-danger'}`} /> Environment Mode
        </div>
        <div className="grid grid-cols-3 gap-1">
          {['easy', 'medium', 'hard'].map(d => (
            <button key={d} onClick={() => configure({ difficulty: d })}
              className={`text-[11.5px] py-1.5 rounded-lg font-display font-bold capitalize border transition-colors ${diff === d ? 'bg-blue/45 border-cyan text-white' : 'border-blue/30 text-slate-400 hover:text-white'}`}>{d}</button>
          ))}
        </div>
        <div className="text-[10.5px] text-slate-500 mt-2 leading-snug">Next episode{config?.adaptive_difficulty ? ' · adaptive ON' : ''}</div>
      </div>
    </aside>
  )
}

function ErrorToast() {
  const { error, clearError } = useSim()
  if (!error) return null
  return (
    <div className="fixed bottom-5 right-5 z-50 max-w-md">
      <div className="panel px-4 py-3 flex items-center gap-3">
        <span className="text-danger font-bold">!</span><span className="text-sm">{error}</span>
        <button onClick={clearError} className="ml-2 text-slate-400 hover:text-white"><X size={16} /></button>
      </div>
    </div>
  )
}

function OfflineBanner() {
  const { connected } = useSim()
  if (connected) return null
  return <div className="absolute top-2 left-1/2 -translate-x-1/2 z-40 chip chip-red"><span className="w-2 h-2 rounded-full bg-danger" />Backend offline — showing last confirmed state</div>
}

export default function App() {
  const loc = useLocation()
  return (
    <div className="h-full flex">
      <AmbientBackground />
      <Sidebar />
      <main className="relative flex-1 min-w-0 overflow-auto scroll-thin p-4">
        <OfflineBanner />
        <Suspense fallback={<div className="h-full grid place-items-center text-slate-400 font-display">Loading 3D scene…</div>}>
          <Routes location={loc}>
            <Route path="/" element={<Dashboard />} />
            <Route path="/dashboard" element={<Navigate to="/" replace />} />
            <Route path="/simulation/3d" element={<Simulation3D />} />
            <Route path="/simulation" element={<Navigate to="/simulation/3d" replace />} />
            <Route path="/simulation/2d" element={<Simulation2D />} />
            <Route path="/2d" element={<Simulation2D />} />
            <Route path="/training" element={<TrainingPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="/report" element={<ReportPage />} />
            <Route path="/voice" element={<VoicePage />} />
            <Route path="/algorithms" element={<AlgorithmsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/about" element={<AboutPage />} />
          </Routes>
        </Suspense>
      </main>
      <ErrorToast />
      <ReportToast />
    </div>
  )
}
