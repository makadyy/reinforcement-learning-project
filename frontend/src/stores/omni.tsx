import { createContext, useCallback, useContext, useEffect, useRef, useState, type MutableRefObject, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, type UiCommand } from '../api/client'
import { ROBOT_COLORS, useSim } from './sim'

export type OmniState = 'IDLE' | 'GREETING' | 'LISTENING' | 'THINKING' | 'SPEAKING' | 'EXPLAINING' | 'WARNING' | 'CELEBRATING'
type Mood = Exclude<OmniState, 'IDLE' | 'LISTENING' | 'THINKING' | 'SPEAKING'>

type Ctx = {
  state: OmniState
  bubble: string
  audioEnabled: boolean
  audioNote: string | null
  speaking: boolean
  level: MutableRefObject<number>
  say: (text: string, mood?: Mood) => Promise<void>
  ask: (text: string) => Promise<string>
  setListening: (on: boolean) => void
  enableAudio: (greeting?: string) => Promise<void>
  disableAudio: () => void
  /** Continuous voice commands (browser recognizer as input only). */
  voiceOn: boolean
  voiceSupported: boolean
  voiceNote: string | null
  heard: string
  startVoice: () => void
  stopVoice: () => void
  /** Start the simulation from a user click: unlock audio, start it, turn on voice commands. */
  startWithVoice: (start: () => Promise<void> | void) => Promise<void>
  /** Last UI command from OMNI (pages apply camera / panel parts; id changes on every command). */
  uiCmd: (UiCommand & { id: number }) | null
}

const OmniContext = createContext<Ctx | null>(null)
const WARN = new Set(['collision', 'battery_depleted', 'battery_warning', 'aisle_blocked', 'charger_outage', 'deadline_missed'])

const strip = (m: string) => m.replace(/^Robot \d+\s*/i, '').replace(/\brobot_(\d+)/gi, 'Robot #$1')
function robotName(id?: string | null) { return id ? ROBOT_COLORS[id]?.label ?? id : 'A robot' }

export function OmniProvider({ children }: { children: ReactNode }) {
  const { events, selectRobot } = useSim()
  const navigate = useNavigate()
  const [uiCmd, setUiCmd] = useState<(UiCommand & { id: number }) | null>(null)
  const [state, setState] = useState<OmniState>('GREETING')
  const [bubble, setBubble] = useState("Welcome to OMNISTOCK! I'm OMNI, your warehouse assistant.")
  const [audioEnabled, setAudioEnabled] = useState(false)
  const [audioNote, setAudioNote] = useState<string | null>(null)
  const [speaking, setSpeaking] = useState(false)
  const level = useRef(0)
  const ctxRef = useRef<AudioContext | null>(null)
  const srcRef = useRef<AudioBufferSourceNode | null>(null)
  const idleTimer = useRef<number | undefined>(undefined)
  const seen = useRef<Set<string> | null>(null)
  const lastReaction = useRef(0)
  const audioOn = useRef(false)

  const backToIdle = useCallback((ms: number) => {
    window.clearTimeout(idleTimer.current)
    idleTimer.current = window.setTimeout(() => setState('IDLE'), ms)
  }, [])

  useEffect(() => { backToIdle(3500); return () => window.clearTimeout(idleTimer.current) }, [backToIdle])

  /** Plays real offline TTS from the backend; OMNI only enters SPEAKING while that audio is actually playing. */
  const playTTS = useCallback(async (text: string, mood: Mood) => {
    const ac = ctxRef.current
    if (!ac) return false
    const res = await fetch('/api/v1/ext/voice_interaction/speak', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) })
    if (!res.ok) { setAudioNote('TTS unavailable on the backend'); return false }
    const data = await res.json()
    const bytes = Uint8Array.from(atob(data.audio_base64), c => c.charCodeAt(0))
    const buf = await ac.decodeAudioData(bytes.buffer)
    srcRef.current?.stop()
    const src = ac.createBufferSource(); src.buffer = buf
    const an = ac.createAnalyser(); an.fftSize = 512
    src.connect(an); an.connect(ac.destination)
    const arr = new Float32Array(an.fftSize)
    let raf = 0
    const tick = () => { an.getFloatTimeDomainData(arr); let s = 0; for (const v of arr) s += v * v; level.current = Math.sqrt(s / arr.length); raf = requestAnimationFrame(tick) }
    srcRef.current = src
    window.clearTimeout(idleTimer.current)
    setSpeaking(true)
    setState(mood === 'EXPLAINING' ? 'SPEAKING' : mood)
    src.onended = () => { cancelAnimationFrame(raf); level.current = 0; setSpeaking(false); if (srcRef.current === src) backToIdle(600) }
    src.start(); tick()
    return true
  }, [backToIdle])

  const say = useCallback(async (text: string, mood: Mood = 'EXPLAINING') => {
    setBubble(text)
    setState(mood)
    if (audioOn.current) {
      try { if (await playTTS(text, mood)) return } catch (e: any) { setAudioNote(`Audio failed: ${e.message}`) }
    }
    backToIdle(Math.min(7000, 2200 + text.length * 45))
  }, [playTTS, backToIdle])

  const ask = useCallback(async (text: string) => {
    window.clearTimeout(idleTimer.current)
    setState('THINKING'); setBubble('…')
    try {
      const r = await api.command(text)
      if (r.ui) {
        const ui = r.ui
        if (ui.route && location.pathname !== ui.route) navigate(ui.route)
        if (ui.robot) selectRobot(ui.robot)
        setUiCmd(p => ({ ...ui, id: (p?.id ?? 0) + 1 }))
      }
      await say(r.reply, r.intent ? 'EXPLAINING' : 'WARNING')
      return r.reply
    } catch (e: any) {
      await say(`I could not reach the backend: ${e.message}`, 'WARNING')
      return ''
    }
  }, [say, navigate, selectRobot])

  const setListening = useCallback((on: boolean) => {
    window.clearTimeout(idleTimer.current)
    if (on) { setState('LISTENING'); setBubble("I'm listening… try “start simulation”.") } else backToIdle(400)
  }, [backToIdle])

  const enableAudio = useCallback(async (greeting = 'Audio enabled. I will read out deliveries and warnings.') => {
    try {
      const ac = ctxRef.current ?? new AudioContext()
      await ac.resume()
      ctxRef.current = ac; audioOn.current = true
      setAudioEnabled(true); setAudioNote(null)
      if (greeting) await say(greeting, 'GREETING')
    } catch (e: any) { setAudioNote(`Could not enable audio: ${e.message}`) }
  }, [say])
  const disableAudio = useCallback(() => { audioOn.current = false; setAudioEnabled(false); srcRef.current?.stop() }, [])

  // ---- voice commands: continuous browser recognition, final phrases go to the backend command parser ----
  const SR = typeof window !== 'undefined' ? ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition) : null
  const recRef = useRef<any>(null)
  const voiceWanted = useRef(false)
  const speakingRef = useRef(false)
  speakingRef.current = speaking
  const [voiceOn, setVoiceOn] = useState(false)
  const [voiceNote, setVoiceNote] = useState<string | null>(null)
  const [heard, setHeard] = useState('')

  const stopVoice = useCallback(() => {
    voiceWanted.current = false; setVoiceOn(false)
    recRef.current?.abort?.(); recRef.current = null
  }, [])

  const startVoice = useCallback(() => {
    if (!SR) { setVoiceNote('Speech recognition is not available in this browser — type commands on the Voice page.'); return }
    if (recRef.current) return
    voiceWanted.current = true
    const r = new SR(); r.lang = 'en-US'; r.continuous = true; r.interimResults = false
    r.onresult = (e: any) => {
      const res = e.results[e.results.length - 1]
      if (!res.isFinal || speakingRef.current) return // ignore OMNI hearing itself
      const t = String(res[0].transcript).trim()
      if (t) { setHeard(t); ask(t) }
    }
    r.onerror = (e: any) => {
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed') { setVoiceNote('Microphone permission denied.'); voiceWanted.current = false; setVoiceOn(false) }
      else if (e.error !== 'no-speech' && e.error !== 'aborted') setVoiceNote(`Microphone: ${e.error}`)
    }
    r.onend = () => {
      recRef.current = null
      if (voiceWanted.current) window.setTimeout(() => { if (voiceWanted.current && !recRef.current) startVoice() }, 300)
      else setVoiceOn(false)
    }
    try { r.start(); recRef.current = r; setVoiceOn(true); setVoiceNote(null) } catch (e: any) { setVoiceNote(`Microphone: ${e.message}`) }
  }, [SR, ask])
  useEffect(() => () => { voiceWanted.current = false; recRef.current?.abort?.() }, [])

  const startWithVoice = useCallback(async (start: () => Promise<void> | void) => {
    startVoice() // must run inside the click gesture
    const p = enableAudio('')
    await start()
    await p
    say(SR ? 'Simulation started. Voice commands are on — say pause, resume, reset, or show robot status.' : 'Simulation started.', 'GREETING')
  }, [startVoice, enableAudio, say, SR])

  // React to real backend events only; dedupe; never replay history that existed before this page loaded.
  useEffect(() => {
    const key = (e: typeof events[number]) => `${e.time}|${e.type}|${e.robot_id ?? ''}|${e.message}`
    if (seen.current == null) { seen.current = new Set(events.map(key)); return }
    const fresh = events.filter(e => !seen.current!.has(key(e)))
    fresh.forEach(e => seen.current!.add(key(e)))
    if (seen.current.size > 600) seen.current = new Set(events.map(key))
    if (!fresh.length || speaking || Date.now() - lastReaction.current < 4000) return
    const del = fresh.find(e => e.type === 'package_delivered')
    const warn = fresh.find(e => WARN.has(e.type))
    if (warn && warn.type !== 'battery_warning') {
      lastReaction.current = Date.now(); say(`Warning! ${warn.robot_id ? robotName(warn.robot_id) + ': ' : ''}${strip(warn.message)}`, 'WARNING')
    } else if (del) {
      lastReaction.current = Date.now(); say(`Great! ${robotName(del.robot_id)} ${strip(del.message)}`, 'CELEBRATING')
    } else if (warn) {
      lastReaction.current = Date.now(); say(`${robotName(warn.robot_id)}: ${strip(warn.message)}`, 'WARNING')
    }
  }, [events, say, speaking])

  return (
    <OmniContext.Provider value={{ state, bubble, audioEnabled, audioNote, speaking, level, say, ask, setListening, enableAudio, disableAudio,
      voiceOn, voiceSupported: !!SR, voiceNote, heard, startVoice, stopVoice, startWithVoice, uiCmd }}>
      {children}
    </OmniContext.Provider>
  )
}

export function useOmni() {
  const c = useContext(OmniContext)
  if (!c) throw new Error('useOmni outside OmniProvider')
  return c
}
