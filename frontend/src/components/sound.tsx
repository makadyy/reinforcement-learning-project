import { AnimatePresence, motion } from 'motion/react'
import { useNavigate } from 'react-router-dom'
import { FileBarChart2, Volume1, Volume2, VolumeX, X } from 'lucide-react'
import { useOmni } from '../stores/omni'
import { VERBOSITY_LABEL, type Verbosity } from '../voice/prefs'

const LEVELS: { id: Verbosity; label: string }[] = [
  { id: 'all', label: 'All' }, { id: 'important', label: 'Key' }, { id: 'critical', label: 'Critical' }, { id: 'off', label: 'Off' },
]

/** Sidebar sound panel: voice on/off, volume, how talkative OMNI is during the simulation. */
export function SoundControl() {
  const o = useOmni()
  const on = o.prefs.enabled
  const Icon = !on ? VolumeX : o.prefs.volume < 0.5 ? Volume1 : Volume2
  return (
    <div className="panel p-3">
      <div className="flex items-center gap-2 mb-2">
        <button onClick={() => (on ? o.disableAudio() : o.enableAudio())} aria-pressed={on} title={on ? 'Mute OMNI' : 'Unmute OMNI'}
          className={`w-8 h-8 rounded-lg grid place-items-center border transition-all ${on ? 'border-cyan/70 text-cyan bg-cyan/10 shadow-[0_0_12px_rgba(24,231,255,.35)]' : 'border-blue/30 text-slate-400'}`}>
          <Icon size={16} className={o.speaking ? 'animate-pulse' : ''} />
        </button>
        <div className="leading-tight">
          <div className="text-[12px] font-display font-bold text-slate-200">OMNI Voice</div>
          <div className={`text-[10.5px] ${on && o.audioLocked ? 'text-cyan animate-pulse' : 'text-slate-400'}`}>{!on ? 'Muted' : o.audioLocked ? 'Click anywhere to hear OMNI' : o.speaking ? 'Speaking…' : 'Ready'}</div>
        </div>
        <input type="range" min={0} max={1} step={0.05} value={o.prefs.volume} disabled={!on} aria-label="Voice volume"
          onChange={e => o.setPrefs({ volume: +e.target.value })} className="ml-auto w-[70px] accent-cyan disabled:opacity-40" />
      </div>
      <div className="grid grid-cols-4 gap-1.5" role="radiogroup" aria-label="Commentary level">
        {LEVELS.map(l => (
          <button key={l.id} role="radio" aria-checked={o.prefs.verbosity === l.id} title={VERBOSITY_LABEL[l.id]} onClick={() => o.setPrefs({ verbosity: l.id })}
            className={`text-[11px] px-1.5 py-1.5 whitespace-nowrap rounded-md font-display font-bold border transition-colors ${o.prefs.verbosity === l.id ? 'bg-blue/45 border-cyan text-white' : 'border-blue/30 text-slate-400 hover:text-white'}`}>{l.label}</button>
        ))}
      </div>
      <div className="text-[10px] text-slate-500 mt-1.5 leading-snug">{VERBOSITY_LABEL[o.prefs.verbosity]}</div>
    </div>
  )
}

/** Appears when an episode finishes and the backend report is ready. */
export function ReportToast() {
  const o = useOmni()
  const nav = useNavigate()
  const r = o.report
  return (
    <AnimatePresence>
      {r && location.pathname !== '/report' && (
        <motion.div key={r.at} initial={{ opacity: 0, x: 40 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: 40 }}
          className="fixed bottom-5 right-5 z-40 w-[340px]">
         <div className={`panel ${r.success ? 'panel-green' : 'panel-cyan'} p-3.5`}>
          <div className="flex items-center gap-2">
            <FileBarChart2 size={18} className={r.success ? 'text-emerald' : 'text-cyan'} />
            <span className="font-display font-bold text-[14px]">Episode {r.episode} report ready</span>
            <button onClick={o.dismissReport} className="ml-auto text-slate-400 hover:text-white" aria-label="Dismiss"><X size={15} /></button>
          </div>
          <p className="text-[12px] text-slate-300 mt-1.5 leading-snug line-clamp-3">{r.text}</p>
          <button onClick={() => { o.dismissReport(); nav('/report') }} className="btn-neon active w-full mt-2.5 !py-1.5 !text-[13px]">Open report</button>
         </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
