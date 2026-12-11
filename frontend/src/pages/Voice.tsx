import { useEffect, useState } from 'react'
import { api } from '../api/client'
import { motion } from 'motion/react'
import { Mic, MicOff, Send, Volume2, VolumeX } from 'lucide-react'
import { useOmni, type OmniState } from '../stores/omni'
import { OmniCanvas } from '../three/OmniModel'
import { BonusTiles, SpeechBubble } from '../components/hud'
import { Item, Stagger } from '../components/ui'

const STATES: OmniState[] = ['IDLE', 'GREETING', 'LISTENING', 'THINKING', 'SPEAKING', 'EXPLAINING', 'WARNING', 'CELEBRATING']

/** OMNI + voice (04_omni_voice_assistant.png). Speech-to-text uses the browser recognizer as an input method;
 *  the spec's MFCC + GMM-HMM recognizer is not built. Spoken replies use the backend's offline TTS. */
export default function VoicePage() {
  const omni = useOmni()
  const listening = omni.voiceOn
  const heard = omni.heard
  const micNote = omni.voiceNote
  const [text, setText] = useState('')
  const [cmds, setCmds] = useState<{ name: string; group: string; examples: string[] }[] | null>(null)
  useEffect(() => { api.commands().then(r => setCmds(r.commands)).catch(() => setCmds([])) }, [])
  const groups = cmds ? [...new Set(cmds.map(c => c.group))].map(g => [g, cmds.filter(c => c.group === g).flatMap(c => c.examples)] as const) : []
  const flash = omni.uiCmd?.panel === 'commands'
  const toggleMic = () => { if (omni.voiceOn) omni.stopVoice(); else omni.startVoice() }

  return (
    <Stagger className="frame min-h-full min-w-[1100px] p-4 flex flex-col gap-4">
      <div className="flex-1 grid gap-4 min-h-[540px]" style={{ gridTemplateColumns: 'minmax(0,1fr) 330px' }}>
        <Item className="relative rounded-2xl overflow-hidden border border-blue/30 bg-[radial-gradient(ellipse_at_35%_60%,rgba(52,120,255,.28),transparent_65%),linear-gradient(180deg,#0a1636,#060c22)]">
          {/* soft warehouse bokeh backdrop (decorative) */}
          <div className="absolute inset-0 opacity-50 pointer-events-none" style={{ background: 'repeating-linear-gradient(90deg, transparent 0 90px, rgba(52,120,255,.08) 90px 96px), radial-gradient(circle at 80% 30%, rgba(255,182,72,.12), transparent 30%)' }} />
          <div className="absolute left-0 bottom-0 w-[62%] h-full"><OmniCanvas state={omni.state} level={omni.level} framing="bust" /></div>
          <SpeechBubble text={omni.bubble} tail="left" className="absolute left-[50%] top-8 w-[min(380px,44%)]" />
          <div className="absolute left-4 bottom-4 flex flex-wrap gap-1.5 max-w-[60%]">
            {STATES.map(s => (
              <span key={s} className={`text-[10.5px] font-display font-bold px-2 py-0.5 rounded-md border ${omni.state === s ? 'border-cyan text-cyan bg-cyan/10 shadow-[0_0_10px_rgba(24,231,255,.4)]' : 'border-blue/25 text-slate-500'}`}>{s}</span>
            ))}
          </div>
        </Item>
        <Item className="panel p-5 flex flex-col items-center text-center">
          <h3 className="panel-title self-start text-[18px]">Voice Control</h3>
          <div className="relative my-6 grid place-items-center">
            {listening && [0, 0.5, 1].map(d => <span key={d} className="absolute w-36 h-36 rounded-full border-2 border-cyan" style={{ animation: `ring-out 1.6s ${d}s ease-out infinite` }} />)}
            <motion.button whileTap={{ scale: 0.94 }} onClick={toggleMic}
              className={`relative w-36 h-36 rounded-full grid place-items-center border-[3px] ${listening ? 'border-cyan bg-cyan/15 shadow-[0_0_40px_rgba(24,231,255,.7)]' : 'border-cyan/70 bg-cyan/5 shadow-[0_0_24px_rgba(24,231,255,.35)]'}`}>
              <span className="absolute inset-3 rounded-full border border-cyan/40" />
              {listening ? <Mic size={52} className="text-cyan drop-shadow-[0_0_10px_#18e7ff]" /> : <MicOff size={48} className="text-cyan/80" />}
            </motion.button>
          </div>
          <div className="font-display font-bold text-[20px] text-cyan">{listening ? 'Listening…' : omni.state === 'THINKING' ? 'Thinking…' : 'Tap to speak'}</div>
          <div className="text-[14px] text-slate-300 mt-1">Tap once, speak one command, then OMNI replies after the microphone closes.</div>
          {heard && <div className="text-[13px] text-slate-400 mt-2">Heard: <b className="text-white">“{heard}”</b></div>}
          {micNote && <div className="text-[12px] text-amber mt-2">{micNote}</div>}
          <form className="flex gap-2 w-full mt-5" onSubmit={e => { e.preventDefault(); if (text.trim()) { void omni.ask(text); setText('') } }}>
            <input className="neon flex-1 min-w-0 !py-2" placeholder="Or type a command…" value={text} onChange={e => setText(e.target.value)} />
            <button className="btn-neon px-3" aria-label="Send"><Send size={16} /></button>
          </form>
          <div className="w-full mt-4 border-t border-blue/20 pt-3 text-left">
            {omni.audioEnabled
              ? <button className="btn-neon w-full" onClick={omni.disableAudio}><Volume2 size={16} className="text-emerald" /> Audio on — mute OMNI</button>
              : <button className="btn-neon w-full active" onClick={() => omni.enableAudio()}><VolumeX size={16} /> Enable Audio</button>}
            <div className="text-[11.5px] text-slate-400 mt-2 leading-snug">
              {omni.audioNote ?? (omni.audioEnabled ? (omni.speaking ? 'Playing offline TTS from the backend…' : 'Replies are spoken with server-side offline TTS (pyttsx3, one fixed voice).')
                : omni.prefs.enabled ? 'The browser blocks audio until your first click on the page.' : 'OMNI is muted. Replies still appear in the speech bubble.')}
            </div>
            <div className="text-[11px] text-slate-500 mt-2 leading-snug">Full command list below. Speech-to-text here is the browser's recognizer; the MFCC + GMM-HMM recognizer is <b className="text-amber">not built</b>.</div>
          </div>
        </Item>
      </div>
      <Item>
        <section key={flash ? omni.uiCmd?.id : 'c'} className={`panel p-4 ${flash ? 'omni-flash' : ''}`}>
          <div className="flex items-center mb-3">
            <h3 className="panel-title">Voice Commands</h3>
            <span className="ml-auto text-[11.5px] text-slate-400">{cmds ? `${cmds.length} intents · keyword rules on the backend · click one to try it` : 'Loading…'}</span>
          </div>
          {cmds && cmds.length === 0 && <div className="text-[13px] text-slate-500">Could not load the command list from the backend.</div>}
          <div className="grid grid-cols-3 gap-x-5 gap-y-3">
            {groups.map(([g, ex]) => (
              <div key={g}>
                <div className="text-[11px] font-display font-bold uppercase tracking-wider text-cyan/80 mb-1.5">{g}</div>
                <div className="flex flex-wrap gap-1.5">
                  {ex.map(e => <button key={e} onClick={() => { void omni.ask(e) }} className="text-[12px] px-2 py-0.5 rounded-md border border-blue/35 bg-white/[.03] text-slate-200 hover:border-cyan hover:text-cyan transition-colors">“{e}”</button>)}
                </div>
              </div>
            ))}
          </div>
        </section>
      </Item>
      <Item><BonusTiles /></Item>
    </Stagger>
  )
}
