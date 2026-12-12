/**
 * OMNI assistant store. Wires the voice pipeline together:
 *   simulation (useSim) → Commentator (what could be said) → SpeechScheduler (whether/when) → playback (audio).
 * Voice generation lives in voice/tts.ts, preferences in voice/prefs.ts.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type MutableRefObject, type ReactNode } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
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
  /** Apply a command reply from any input path (typed, browser recognizer, GMM-HMM): UI changes + spoken reply. */
  applyReply: (r: { reply: string; intent?: string | null; ui?: UiCommand | null }) => void
  /** Stop current speech and drop queued speech (does not mute future speech). */
  stopSpeech: () => void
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
  const location = useLocation()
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
  const activeSourceRef = useRef<AudioBufferSourceNode | null>(null)
  const gainRef = useRef<GainNode | null>(null)
  const idleTimer = useRef<number | undefined>(undefined)
  const prefsRef = useRef(prefs); prefsRef.current = prefs
  const unlockedRef = useRef(false); unlockedRef.current = unlocked
  const [voiceOn, setVoiceOn] = useState(false)
  const [voiceNote, setVoiceNote] = useState<string | null>(null)
  const [heard, setHeard] = useState('')
  const recRef = useRef<any>(null)
  const voiceWanted = useRef(false)
  const voiceEndTimer = useRef<number | null>(null)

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
  /** One active source only. On abort, src.stop() is requested and this Promise resolves from onended. */
  const play = useCallback(async (u: Utterance, signal: AbortSignal) => {
    const mood: Mood = u.mood ?? 'EXPLAINING'
    window.clearTimeout(idleTimer.current)
    setBubble(u.text)
    setState(mood)
    const ac = ctxRef.current
    const audible = prefsRef.current.enabled && unlockedRef.current && ac && ac.state === 'running'

    if (!audible) {
      await new Promise<void>(resolve => {
        let settled = false
        const finish = () => {
          if (settled) return
          settled = true
          window.clearTimeout(timer)
          signal.removeEventListener('abort', finish)
          resolve()
        }
        const timer = window.setTimeout(finish, Math.min(6000, 1400 + u.text.length * 40))
        signal.addEventListener('abort', finish, { once: true })
        if (signal.aborted) finish()
      })
      if (!signal.aborted) backToIdle(400)
      return
    }

    let buf: AudioBuffer
    try {
      buf = await synthesize(ac!, u.text, prefsRef.current.rate, signal)
    } catch (e: any) {
      if (signal.aborted || e?.name === 'AbortError') return
      setAudioNote(e.message)
      backToIdle(2500)
      throw e
    }
    if (signal.aborted) return

    setAudioNote(null)
    const src = ac!.createBufferSource()
    src.buffer = buf
    activeSourceRef.current = src
    const an = ac!.createAnalyser()
    an.fftSize = 512
    src.connect(an)
    an.connect(gainRef.current!)
    const arr = new Float32Array(an.fftSize)
    let raf = 0
    let settled = false
    let guard: number | undefined
    setSpeaking(true)
    setState(mood === 'EXPLAINING' ? 'SPEAKING' : mood)

    await new Promise<void>(resolve => {
      const finish = () => {
        if (settled) return
        settled = true
        if (guard !== undefined) window.clearTimeout(guard)
        if (stopFallback !== undefined) window.clearTimeout(stopFallback)
        signal.removeEventListener('abort', abortPlayback)
        src.onended = null
        cancelAnimationFrame(raf)
        try { src.disconnect() } catch { /* already disconnected */ }
        try { an.disconnect() } catch { /* already disconnected */ }
        if (activeSourceRef.current === src) activeSourceRef.current = null
        level.current = 0
        setSpeaking(false)
        resolve()
      }
      let stopFallback: number | undefined
      const requestStop = () => {
        if (settled) return
        try {
          src.stop()
          // Web Audio normally fires onended immediately after stop; this bounded fallback
          // handles browsers that fail to dispatch it while ensuring the source is stopped first.
          stopFallback = window.setTimeout(finish, 250)
        } catch { finish() }
      }
      const abortPlayback = () => requestStop()
      const tick = () => {
        if (settled || signal.aborted) return
        an.getFloatTimeDomainData(arr)
        let sum = 0
        for (const v of arr) sum += v * v
        level.current = Math.sqrt(sum / arr.length)
        raf = requestAnimationFrame(tick)
      }
      src.onended = finish
      signal.addEventListener('abort', abortPlayback, { once: true })
      guard = window.setTimeout(requestStop, buf.duration * 1000 + 2000)
      if (signal.aborted) { abortPlayback(); return }
      try { src.start(); tick() } catch { finish() }
    })
    if (!signal.aborted) backToIdle(600)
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
    const next = { ...prefsRef.current, ...p }
    prefsRef.current = next // scheduler reads this ref synchronously during live queue filtering
    setPrefsState(next)
    savePrefs(next)
    if (gainRef.current) gainRef.current.gain.value = next.volume
    if (p.enabled === false) scheduler.clear()
    if (p.verbosity !== undefined) scheduler.setVerbosity(p.verbosity)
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
    scheduler.enqueue({ text: GREETING, mood: 'GREETING', priority: 'user', allowWhenOff: false, key: 'greeting' })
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
      seen.current = new Set(events.map(key)); lastSnap.current = snapshot; return
    }
    const fresh = events.filter(e => !seen.current!.has(key(e))).reverse()   // oldest first
    fresh.forEach(e => seen.current!.add(key(e)))
    if (seen.current.size > 800) seen.current = new Set(events.map(key))
    if (!fresh.length && snapshot === lastSnap.current) return
    if (fresh.length > 8) {
      // catch-up burst (tab was hidden / reconnect): old news, stay quiet and re-sync
      commentator.reset(); lastSnap.current = snapshot; return
    }
    lastSnap.current = snapshot
    for (const u of commentator.observe(snapshot, fresh, config, episode)) scheduler.enqueue(u)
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
  const applyReply = useCallback((r: { reply: string; intent?: string | null; ui?: UiCommand | null }) => {
    if (r.ui) {
      const ui = r.ui
      if (ui.route && location.pathname !== ui.route) navigate(ui.route)
      if (ui.robot) selectRobot(ui.robot)
      setUiCmd(p => ({ ...ui, id: (p?.id ?? 0) + 1 }))
    }
    scheduler.resume()
    scheduler.enqueue({ text: r.reply, mood: r.intent ? 'EXPLAINING' : 'WARNING', priority: 'user' })
  }, [scheduler, navigate, selectRobot, location.pathname])

  const ask = useCallback(async (text: string) => {
    const command = text.trim()
    if (!command) return ''
    // Claim the audio turn before stopping the recognizer, so there is no resume/play race.
    scheduler.suspend()
    voiceWanted.current = false
    setVoiceOn(false)
    const recognizer = recRef.current
    if (recognizer) {
      await new Promise<void>(resolve => {
        let settled = false
        const finish = () => {
          if (settled) return
          settled = true
          window.clearTimeout(fallback)
          if (voiceEndTimer.current != null) window.clearTimeout(voiceEndTimer.current)
          voiceEndTimer.current = null
          resolve()
        }
        const fallback = window.setTimeout(() => {
          // If a browser fails to dispatch onend, force-close capture before speech resumes.
          try { recognizer.abort?.() } catch { /* already ended */ }
          finish()
        }, 900)
        // This is an explicit typed-command takeover. Do not run a pending voice
        // transcript callback from the previous recognizer turn a second time.
        recognizer.onend = () => finish()
        recognizer.onresult = null
        try { recognizer.stop?.() } catch { finish() }
      })
    }
    recRef.current = null
    window.clearTimeout(idleTimer.current)
    setState('THINKING'); setBubble('…')
    try {
      const r = await api.command(command)
      applyReply(r)
      return r.reply
    } catch (e: any) {
      scheduler.resume()
      scheduler.enqueue({ text: `I could not reach the backend: ${e.message}`, mood: 'WARNING', priority: 'user' })
      return ''
    }
  }, [scheduler, applyReply])

  const setListening = useCallback((on: boolean) => {
    window.clearTimeout(idleTimer.current)
    if (on) {
      scheduler.suspend() // stop current TTS and discard narration before opening the microphone
      setState('LISTENING')
      setBubble("I'm listening… speak now. OMNI will stay silent until your command is processed.")
    } else {
      scheduler.resume()
      backToIdle(400)
    }
  }, [backToIdle, scheduler])

  const enableAudio = useCallback(async (greeting = 'Voice on. I will speak up for deliveries, problems and summaries.') => {
    setPrefs({ enabled: true })
    prefsRef.current = { ...prefsRef.current, enabled: true }
    if (await unlock()) { setAudioNote(null); sessionStorage.setItem(GREETED, '1'); if (greeting) say(greeting, 'GREETING') }
    else setAudioNote('The browser is still blocking audio.')
  }, [setPrefs, unlock, say])
  const disableAudio = useCallback(() => setPrefs({ enabled: false }), [setPrefs])

  // ------------------------------------------------------------------ voice commands (browser recognizer as input only)
  const SR = typeof window !== 'undefined' ? ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition) : null

  const stopVoice = useCallback(() => {
    voiceWanted.current = false
    const rec = recRef.current
    if (rec) {
      setVoiceOn(true) // keep the UI in Listening until microphone shutdown is confirmed
      // Keep the scheduler suspended until the recognizer confirms onend. Releasing
      // audio immediately after abort can let TTS leak into the microphone tail.
      try { rec.stop?.() } catch {
        try { rec.abort?.() } catch { /* recognizer may already have ended */ }
      }
      if (voiceEndTimer.current != null) window.clearTimeout(voiceEndTimer.current)
      voiceEndTimer.current = window.setTimeout(() => {
        if (recRef.current === rec) {
          try { rec.abort?.() } catch { /* recognizer may already have ended */ }
          recRef.current = null
          setVoiceOn(false)
          setListening(false)
        }
        voiceEndTimer.current = null
      }, 900)
      return
    }
    setVoiceOn(false)
    setListening(false)
  }, [setListening])

  const lastVoiceRoute = useRef(location.pathname)
  useEffect(() => {
    if (lastVoiceRoute.current !== location.pathname) {
      lastVoiceRoute.current = location.pathname
      if (voiceWanted.current) stopVoice()
    }
  }, [location.pathname, stopVoice])

  const startVoice = useCallback(() => {
    if (!SR) {
      setVoiceNote('Speech recognition is not available in this browser — type commands on the Voice page.')
      return
    }
    if (recRef.current) return
    setListening(true)
    voiceWanted.current = true
    let handled = false
    let pendingTranscript = ''
    let turnFinished = false
    let endWatchdog: number | undefined
    const r = new SR()
    r.lang = 'en-US'
    r.continuous = false
    r.interimResults = true
    r.onresult = (e: any) => {
      if (!voiceWanted.current || handled) return
      for (let i = e.resultIndex ?? 0; i < e.results.length; i++) {
        const result = e.results[i]
        if (!result.isFinal) continue
        const transcript = String(result[0]?.transcript ?? '').trim()
        if (!transcript) continue
        handled = true
        pendingTranscript = transcript
        setHeard(transcript)
        // Wait for onend before calling the backend: the microphone must close first.
        try {
          r.stop()
          endWatchdog = window.setTimeout(() => {
            try { r.abort?.() } catch { /* already ended */ }
            finishTurn()
          }, 700)
        } catch { finishTurn() }
        break
      }
    }
    r.onerror = (e: any) => {
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
        setVoiceNote('Microphone permission denied.')
        stopVoice() // keep audio suspended until onend or the bounded shutdown watchdog
      } else if (e.error !== 'no-speech' && e.error !== 'aborted') {
        setVoiceNote(`Microphone: ${e.error}`)
        stopVoice()
      }
    }
    const finishTurn = () => {
      if (turnFinished) return
      turnFinished = true
      if (endWatchdog !== undefined) window.clearTimeout(endWatchdog)
      if (voiceEndTimer.current != null) window.clearTimeout(voiceEndTimer.current)
      voiceEndTimer.current = null
      if (recRef.current === r) recRef.current = null
      if (handled && pendingTranscript) {
        voiceWanted.current = false
        setVoiceOn(false)
        void ask(pendingTranscript)
      } else if (voiceWanted.current) {
        voiceWanted.current = false
        setVoiceOn(false)
        setVoiceNote('No speech detected. Tap the microphone and try again.')
        setListening(false)
      } else {
        setVoiceOn(false)
        setListening(false) // only release the audio turn once the browser confirms microphone closure
      }
    }
    r.onend = finishTurn
    try {
      r.start()
      recRef.current = r
      setVoiceOn(true)
      setVoiceNote(null)
    } catch (e: any) {
      voiceWanted.current = false
      setVoiceOn(false)
      setVoiceNote(`Microphone: ${e.message}`)
      setListening(false)
    }
  }, [SR, ask, setListening, stopVoice])

  useEffect(() => () => {
    voiceWanted.current = false
    try { recRef.current?.abort?.() } catch { /* recognizer may already be closed */ }
    recRef.current = null
    scheduler.clear()
    const active = activeSourceRef.current
    activeSourceRef.current = null
    try { active?.stop() } catch { /* source may already have ended */ }
    const context = ctxRef.current
    ctxRef.current = null
    gainRef.current = null
    void context?.close().catch(() => {})
  }, [scheduler])

  const startWithVoice = useCallback(async (start: () => Promise<void> | void) => {
    startVoice() // must run inside the initiating click gesture
    await unlock()
    sessionStorage.setItem(GREETED, '1')
    await start()
    if (voiceWanted.current && recRef.current) {
      setBubble('Simulation started. OMNI is listening; tap the microphone again after each command.')
      setState('LISTENING')
    } else {
      setBubble(SR ? 'Simulation started. Tap the microphone when you are ready to speak.' : 'Simulation started. Speech recognition is unavailable; use typed commands.')
      setState('IDLE')
    }
  }, [startVoice, unlock, SR])

  // read-only hook for verification in the browser console
  useEffect(() => { (window as any).__omniSpeech = () => scheduler.log }, [scheduler])

  return (
    <OmniContext.Provider value={{
      state, bubble, audioEnabled: prefs.enabled && unlocked, audioLocked: !unlocked, audioNote, speaking, level, prefs, setPrefs,
      say, ask, applyReply, stopSpeech: () => scheduler.clear(), setListening, enableAudio, disableAudio, speechLog: () => scheduler.log, report, dismissReport: () => setReport(null),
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
