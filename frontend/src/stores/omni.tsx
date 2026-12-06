/**
 * OMNI assistant store. Wires the voice pipeline together:
 *   simulation (useSim) → Commentator (what could be said) → SpeechScheduler (whether/when) → playback (audio).
 * Voice generation lives in voice/tts.ts, preferences in voice/prefs.ts.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type MutableRefObject, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, type UiCommand } from '../api/client'
import { useSim } from './sim'
import { synthesize } from '../voice/tts'
import { SpeechScheduler, type Mood as SpeechMood, type Priority, type SpeechLogEntry, type Utterance } from '../voice/scheduler'
import { Commentator } from '../voice/commentary'
import { loadPrefs, savePrefs, type VoicePrefs } from '../voice/prefs'

export type OmniState = 'IDLE' | 'GREETING' | 'LISTENING' | 'THINKING' | 'SPEAKING' | 'EXPLAINING' | 'WARNING' | 'CELEBRATING'
type Mood = SpeechMood

export type ReportNotice = { episode: number; success: boolean; text: string; at: number }

type Ctx = {
  state: OmniState
  bubble: string
  /** Voice output preference AND the browser has allowed audio. */
  audioEnabled: boolean
  /** Browser still blocks audio (autoplay policy) until the first click / key press. */
  audioLocked: boolean
  audioNote: string | null
  speaking: boolean
  level: MutableRefObject<number>
  prefs: VoicePrefs
  setPrefs: (p: Partial<VoicePrefs>) => void
  say: (text: string, mood?: Mood, priority?: Priority, key?: string) => void
  ask: (text: string) => Promise<string>
  setListening: (on: boolean) => void
  enableAudio: (greeting?: string) => Promise<void>
  disableAudio: () => void
  speechLog: () => SpeechLogEntry[]
  report: ReportNotice | null
  dismissReport: () => void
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
const GREETED = 'omnistock.greeted'
const GREETING = "Welcome to OMNISTOCK. I'm OMNI, your warehouse assistant. Everything is ready — let's get things moving."

export function OmniProvider({ children }: { children: ReactNode }) {
  const { events, snapshot, config, episode, selectRobot } = useSim()
  const navigate = useNavigate()
  const [uiCmd, setUiCmd] = useState<(UiCommand & { id: number }) | null>(null)
  const [state, setState] = useState<OmniState>('GREETING')
  const [bubble, setBubble] = useState("Welcome to OMNISTOCK! I'm OMNI, your warehouse assistant.")
  const [prefs, setPrefsState] = useState<VoicePrefs>(loadPrefs)
  const [unlocked, setUnlocked] = useState(false)
  const [audioNote, setAudioNote] = useState<string | null>(null)
  const [speaking, setSpeaking] = useState(false)
  const [report, setReport] = useState<ReportNotice | null>(null)
  const level = useRef(0)
  const ctxRef = useRef<AudioContext | null>(null)
  const gainRef = useRef<GainNode | null>(null)
  const idleTimer = useRef<number | undefined>(undefined)
  const prefsRef = useRef(prefs); prefsRef.current = prefs
  const unlockedRef = useRef(false); unlockedRef.current = unlocked

  const backToIdle = useCallback((ms: number) => {
    window.clearTimeout(idleTimer.current)
    idleTimer.current = window.setTimeout(() => setState('IDLE'), ms)
  }, [])
  useEffect(() => { backToIdle(3500); return () => window.clearTimeout(idleTimer.current) }, [backToIdle])

  // ------------------------------------------------------------------ audio graph (one context, one voice)
  const ensureContext = useCallback(() => {
    if (ctxRef.current) return ctxRef.current
    const ac = new AudioContext()
    const gain = ac.createGain(); gain.gain.value = prefsRef.current.volume
    const comp = ac.createDynamicsCompressor()                 // evens out loudness between lines
    comp.threshold.value = -20; comp.ratio.value = 3; comp.attack.value = 0.01; comp.release.value = 0.25
    gain.connect(comp); comp.connect(ac.destination)
    ctxRef.current = ac; gainRef.current = gain
    return ac
  }, [])

  /** Playback for one utterance. Resolves when it has finished (or was aborted). */
  const play = useCallback(async (u: Utterance, signal: AbortSignal) => {
    const mood: Mood = u.mood ?? 'EXPLAINING'
    window.clearTimeout(idleTimer.current)
    setBubble(u.text)
    setState(mood)
    const ac = ctxRef.current
    const audible = prefsRef.current.enabled && unlockedRef.current && ac && ac.state === 'running'
    if (!audible) {
      // silent mode: same pacing, the bubble carries the message
      await new Promise<void>(res => { const t = window.setTimeout(res, Math.min(6000, 1400 + u.text.length * 40)); signal.addEventListener('abort', () => { window.clearTimeout(t); res() }) })
      backToIdle(400)
      return
    }
    let buf: AudioBuffer
    try { buf = await synthesize(ac!, u.text, prefsRef.current.rate) } catch (e: any) {
      setAudioNote(e.message); backToIdle(2500); throw e
    }
    if (signal.aborted) return
    setAudioNote(null)
    const src = ac!.createBufferSource(); src.buffer = buf
    const an = ac!.createAnalyser(); an.fftSize = 512
    src.connect(an); an.connect(gainRef.current!)
    const arr = new Float32Array(an.fftSize)
    let raf = 0
    const tick = () => { an.getFloatTimeDomainData(arr); let s = 0; for (const v of arr) s += v * v; level.current = Math.sqrt(s / arr.length); raf = requestAnimationFrame(tick) }
    setSpeaking(true)
    setState(mood === 'EXPLAINING' ? 'SPEAKING' : mood)
    await new Promise<void>(res => {
      // watchdog: if the audio clock stalls (no output device, background tab) 'ended' never fires - don't jam the queue
      const guard = window.setTimeout(() => { try { src.stop() } catch { /* already stopped */ } res() }, buf.duration * 1000 + 1500)
      src.onended = () => { window.clearTimeout(guard); res() }
      signal.addEventListener('abort', () => { window.clearTimeout(guard); try { src.stop() } catch { /* already stopped */ } res() })
      src.start(); tick()
    })
    cancelAnimationFrame(raf); level.current = 0
    setSpeaking(false)
    backToIdle(600)
  }, [backToIdle])

  const scheduler = useMemo(() => new SpeechScheduler({
    play: (u, s) => play(u, s),
    verbosity: () => prefsRef.current.verbosity,
  }), [play])

  const say = useCallback((text: string, mood: Mood = 'EXPLAINING', priority: Priority = 'user', key?: string) => {
    scheduler.enqueue({ text, mood, priority, key })
  }, [scheduler])

  // ------------------------------------------------------------------ preferences
  const setPrefs = useCallback((p: Partial<VoicePrefs>) => {
    setPrefsState(prev => {
      const next = { ...prev, ...p }
      savePrefs(next)
      if (gainRef.current) gainRef.current.gain.value = next.volume
      if (p.enabled === false) scheduler.clear()
      return next
    })
  }, [scheduler])

  // ------------------------------------------------------------------ welcome greeting + autoplay unlock
  const unlock = useCallback(async () => {
    try {
      const ac = ensureContext()
      if (ac.state !== 'running') await ac.resume()
      if (ac.state === 'running') { setUnlocked(true); unlockedRef.current = true; return true }
    } catch { /* blocked */ }
    return false
  }, [ensureContext])

  const greetOnce = useCallback(() => {
    if (sessionStorage.getItem(GREETED)) return
    sessionStorage.setItem(GREETED, '1')
    scheduler.enqueue({ text: GREETING, mood: 'GREETING', priority: 'user', key: 'greeting' })
  }, [scheduler])

  useEffect(() => {
    let done = false
    const remove = () => { window.removeEventListener('pointerdown', onGesture, true); window.removeEventListener('keydown', onGesture, true) }
    const onGesture = async () => {
      if (done) return
      done = true
      remove()
      if (await unlock() && prefsRef.current.enabled) greetOnce()
    }
    // Autoplay: play right away only when the browser says audio may start (getAutoplayPolicy / prior activation);
    // otherwise wait silently for the first click or key press - no blocked-playback attempts, no console errors.
    const policy = (navigator as any).getAutoplayPolicy?.('audiocontext')
    const mayAutoplay = policy === 'allowed' || (policy == null && (navigator as any).userActivation?.hasBeenActive)
    if (mayAutoplay) {
      const ac = ensureContext()
      if (ac.state === 'running') { setUnlocked(true); unlockedRef.current = true; done = true; if (prefsRef.current.enabled) greetOnce(); return remove }
    }
    window.addEventListener('pointerdown', onGesture, true); window.addEventListener('keydown', onGesture, true)
    return remove
  }, [ensureContext, unlock, greetOnce])

  // ------------------------------------------------------------------ commentary from real simulation data
  const commentator = useMemo(() => new Commentator(), [])
  const seen = useRef<Set<string> | null>(null)
  const lastSnap = useRef(snapshot)
  useEffect(() => {
    const key = (e: typeof events[number]) => `${e.time}|${e.type}|${e.robot_id ?? ''}|${e.message}`
    // Baseline = the first real data from the backend: history that existed before this page loaded is never narrated.
    if (seen.current == null) {
      if (!events.length && !snapshot) return
      seen.current = new Set(events.map(key)); commentator.rememberPaths(snapshot); lastSnap.current = snapshot; return
    }
    const fresh = events.filter(e => !seen.current!.has(key(e))).reverse()   // oldest first
    fresh.forEach(e => seen.current!.add(key(e)))
    if (seen.current.size > 800) seen.current = new Set(events.map(key))
    if (!fresh.length && snapshot === lastSnap.current) return
    if (fresh.length > 8) {
      // catch-up burst (tab was hidden / reconnect): old news, stay quiet and re-sync
      commentator.reset(); commentator.rememberPaths(snapshot); lastSnap.current = snapshot; return
    }
    lastSnap.current = snapshot
    for (const u of commentator.observe(snapshot, fresh, config, episode)) scheduler.enqueue(u)
    commentator.rememberPaths(snapshot)
    // episode finished → fetch the generated report and give a short spoken summary
    if (fresh.some(e => e.type === 'episode_end')) {
      api.report().then(r => {
        if (!r.available || !r.summary || !r.episode) return
        setReport({ episode: r.episode.episode, success: r.summary.success, text: r.summary.text, at: Date.now() })
        scheduler.enqueue({ text: r.summary.speech, priority: 'high', mood: r.summary.success ? 'CELEBRATING' : 'EXPLAINING', key: 'episode_summary', cooldownMs: 30_000, ttlMs: 25_000, supersedes: true })
      }).catch(() => {})
    }
  }, [events, snapshot, config, episode, commentator, scheduler])

  // ------------------------------------------------------------------ commands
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
      scheduler.enqueue({ text: r.reply, mood: r.intent ? 'EXPLAINING' : 'WARNING', priority: 'user' })
      return r.reply
    } catch (e: any) {
      scheduler.enqueue({ text: `I could not reach the backend: ${e.message}`, mood: 'WARNING', priority: 'user' })
      return ''
    }
  }, [scheduler, navigate, selectRobot])

  const setListening = useCallback((on: boolean) => {
    window.clearTimeout(idleTimer.current)
    if (on) { setState('LISTENING'); setBubble("I'm listening… try “open status” or “start simulation”.") } else backToIdle(400)
  }, [backToIdle])

  const enableAudio = useCallback(async (greeting = 'Voice on. I will speak up for deliveries, problems and summaries.') => {
    setPrefs({ enabled: true })
    prefsRef.current = { ...prefsRef.current, enabled: true }
    if (await unlock()) { setAudioNote(null); sessionStorage.setItem(GREETED, '1'); if (greeting) say(greeting, 'GREETING') }
    else setAudioNote('The browser is still blocking audio.')
  }, [setPrefs, unlock, say])
  const disableAudio = useCallback(() => setPrefs({ enabled: false }), [setPrefs])

  // ------------------------------------------------------------------ voice commands (browser recognizer as input only)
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
    await unlock()
    sessionStorage.setItem(GREETED, '1')
    await start()
    say(SR ? 'Simulation started. Voice commands are on — say pause, open status, or what happened.' : 'Simulation started.', 'GREETING')
  }, [startVoice, unlock, say, SR])

  // read-only hook for verification in the browser console
  useEffect(() => { (window as any).__omniSpeech = () => scheduler.log }, [scheduler])

  return (
    <OmniContext.Provider value={{
      state, bubble, audioEnabled: prefs.enabled && unlocked, audioLocked: !unlocked, audioNote, speaking, level, prefs, setPrefs,
      say, ask, setListening, enableAudio, disableAudio, speechLog: () => scheduler.log, report, dismissReport: () => setReport(null),
      voiceOn, voiceSupported: !!SR, voiceNote, heard, startVoice, stopVoice, startWithVoice, uiCmd,
    }}>
      {children}
    </OmniContext.Provider>
  )
}

export function useOmni() {
  const c = useContext(OmniContext)
  if (!c) throw new Error('useOmni outside OmniProvider')
  return c
}
