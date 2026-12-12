import { useCallback, useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { AudioLines, BrainCircuit, CircleStop, Loader2, Mic, Square, Upload, Volume2 } from 'lucide-react'
import { voiceApi, type RecognizeResult, type TrainJob, type VoiceStatus } from '../api/voice'
import { micPermission, startRecording, type MicPermission, type Recording } from '../voice/recorder'
import { useOmni } from '../stores/omni'

type Phase = 'idle' | 'opening' | 'recording' | 'processing'
type Mode = 'command' | 'sample'
const SPEAKER_RE = /^[A-Za-z0-9_-]{1,40}$/
const SPEAKER_KEY = 'omnistock.voice.speaker'
const pct = (v: number | null | undefined) => (v == null ? '—' : `${(100 * v).toFixed(1)}%`)

/** Offline voice commands: browser records WAV (16 kHz mono) -> backend MFCC + GMM-HMM -> commands.py. */
export function GmmHmmVoicePanel() {
  const omni = useOmni()
  const [status, setStatus] = useState<VoiceStatus | null>(null)
  const [statusErr, setStatusErr] = useState<string | null>(null)
  const [perm, setPerm] = useState<MicPermission>('unknown')
  const [phase, setPhase] = useState<Phase>('idle')
  const [mode, setMode] = useState<Mode>('command')
  const [result, setResult] = useState<RecognizeResult | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [label, setLabel] = useState('start')
  const [speaker, setSpeaker] = useState(() => localStorage.getItem(SPEAKER_KEY) ?? '')
  const [sampleNote, setSampleNote] = useState<string | null>(null)
  const [job, setJob] = useState<TrainJob | null>(null)
  const recRef = useRef<Recording | null>(null)
  const modeRef = useRef<Mode>('command')
  const finishRef = useRef<() => Promise<void>>(async () => {})

  const refresh = useCallback(() => voiceApi.status()
    .then(s => { setStatus(s); setStatusErr(null); if (s.training_job) setJob(s.training_job) })
    .catch(e => setStatusErr(e.message)), [])
  useEffect(() => { void refresh(); void micPermission().then(setPerm) }, [refresh])
  useEffect(() => () => recRef.current?.cancel(), [])
  useEffect(() => {
    if (job?.state !== 'running') return
    const id = job.job_id
    const t = window.setInterval(() => {
      voiceApi.trainStatus(id).then(j => { setJob(j); if (j.state !== 'running') void refresh() }).catch(() => {})
    }, 1500)
    return () => window.clearInterval(t)
  }, [job?.state, job?.job_id, refresh])

  const phraseOf = (l: string) => l === '_oov' ? 'a non-command phrase' : status?.commands.find(c => c.label === l)?.phrase ?? l

  const finish = useCallback(async () => {
    const r = recRef.current
    if (!r) return
    recRef.current = null
    setPhase('processing')
    const m = modeRef.current
    try {
      const wav = await r.stop()
      if (m === 'command') {
        const res = await voiceApi.recognize(wav)
        setResult(res)
        // Accepted -> reply from assistant/commands.py; rejected -> clarification (nothing executed).
        omni.applyReply(res.accepted && res.command ? res.command : { reply: res.reply, intent: null })
      } else {
        const out = await voiceApi.addSample(wav, label, speaker.trim())
        localStorage.setItem(SPEAKER_KEY, speaker.trim())
        setSampleNote(`Saved ${out.sample.path} — ${out.recordings.per_label[label] ?? 0} take(s) of “${phraseOf(label)}”.`)
        omni.setListening(false)
        void refresh()
      }
    } catch (e: any) {
      omni.setListening(false)
      if (m === 'command') setNote(e.message); else setSampleNote(e.message)
    } finally {
      setPhase('idle')
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [omni, label, speaker, refresh, status])
  finishRef.current = finish

  const begin = async (m: Mode) => {
    if (phase !== 'idle') return
    if (m === 'sample' && !SPEAKER_RE.test(speaker.trim())) { setSampleNote('Enter a speaker id first (letters, digits, _ or -).'); return }
    if (m === 'command' && !status?.model_loaded) { setNote('No GMM-HMM model is loaded yet — record samples and train first.'); return }
    modeRef.current = m
    setMode(m); setNote(null); setSampleNote(null)
    setPhase('opening')
    omni.setListening(true) // stop TTS first: OMNI's own voice must never be recorded
    try {
      recRef.current = await startRecording(m === 'command' ? 3500 : 4000, () => { void finishRef.current() })
      setPerm('granted')
      setPhase('recording')
    } catch (e: any) {
      omni.setListening(false)
      setPhase('idle')
      const denied = e?.name === 'NotAllowedError' || e?.name === 'SecurityError'
      if (denied) setPerm('denied')
      const msg = denied ? 'Microphone permission denied. Allow it from the address bar and try again.' : `Microphone: ${e?.message ?? e}`
      if (m === 'command') setNote(msg); else setSampleNote(msg)
    }
  }

  const train = async () => {
    try { const j = await voiceApi.train('real'); setJob({ job_id: j.job_id, state: 'running' }) }
    catch (e: any) { setSampleNote(e.message) }
  }

  const recording = phase === 'recording'
  const busy = phase !== 'idle'
  const synthetic = status?.dataset_kind === 'synthetic_tts_smoke_test'
  const ev = status?.eval_summary
  const permColor = perm === 'granted' ? 'text-emerald' : perm === 'denied' ? 'text-danger' : 'text-slate-300'

  return (
    <section className="panel p-4">
      <div className="flex items-center gap-2 mb-3 flex-wrap">
        <h3 className="panel-title">Offline Voice Recognition</h3>
        <span className="chip chip-violet text-[11px]">MFCC + GMM-HMM</span>
        {status?.model_id && <span className="chip text-[11px]" title={status.model_id}>model {status.model_id}</span>}
        <span className="ml-auto text-[11.5px] text-slate-400">{status?.audio_policy ?? 'Audio is processed by the local backend only.'}</span>
      </div>
      {statusErr && <div className="text-[12px] text-amber mb-2">Voice API unavailable: {statusErr}</div>}
      {synthetic && (
        <div className="mb-3 rounded-lg border border-amber/60 bg-amber/10 px-3 py-2 text-[12px] text-amber leading-snug" title={status?.disclaimer ?? ''}>
          <b>Synthetic smoke-test model.</b> It was trained and evaluated only on offline TTS audio, not on real human speech. Its numbers do not show how well it recognises people. Record real samples below and retrain.
        </div>
      )}
      {status && !status.model_loaded && (
        <div className="mb-3 text-[12.5px] text-slate-300">No GMM-HMM model is loaded{status.model_error ? ` (${status.model_error})` : ''}. Record training samples on the right, then train.</div>
      )}

      <div className="grid gap-4" style={{ gridTemplateColumns: 'minmax(0,1fr) minmax(0,1fr)' }}>
        {/* ---------------------------------------------------- recognise */}
        <div className="flex flex-col items-center text-center">
          <div className="relative my-3 grid place-items-center">
            {recording && mode === 'command' && [0, 0.5].map(d => <span key={d} className="absolute w-24 h-24 rounded-full border-2 border-violet" style={{ animation: `ring-out 1.6s ${d}s ease-out infinite` }} />)}
            <motion.button whileTap={{ scale: 0.94 }} disabled={busy && !(recording && mode === 'command')}
              onClick={() => { if (recording && mode === 'command') void finish(); else void begin('command') }}
              aria-label={recording ? 'Stop recording' : 'Record a voice command'}
              className={`relative w-24 h-24 rounded-full grid place-items-center border-[3px] transition-colors ${recording && mode === 'command' ? 'border-violet bg-violet/20 shadow-[0_0_34px_rgba(196,92,255,.7)]' : 'border-violet/70 bg-violet/5 shadow-[0_0_20px_rgba(196,92,255,.3)]'} disabled:opacity-50`}>
              {phase === 'processing' && mode === 'command' ? <Loader2 size={36} className="text-violet animate-spin" />
                : recording && mode === 'command' ? <Square size={32} className="text-violet" /> : <AudioLines size={38} className="text-violet" />}
            </motion.button>
          </div>
          <div className="font-display font-bold text-[16px] text-violet">
            {phase === 'opening' && mode === 'command' ? 'Opening microphone…' : recording && mode === 'command' ? 'Recording… tap to stop' : phase === 'processing' && mode === 'command' ? 'Recognising (MFCC → GMM-HMM)…' : 'Tap, say one command'}
          </div>
          <div className="text-[12px] mt-1">Microphone permission: <b className={permColor}>{perm}</b></div>
          {note && <div className="text-[12px] text-amber mt-1">{note}</div>}

          {result && (
            <div className={`w-full mt-3 rounded-xl border px-3 py-2 text-left text-[12.5px] ${result.accepted ? 'border-emerald/60 bg-emerald/5' : 'border-amber/60 bg-amber/5'}`}>
              <div className="flex items-center gap-2">
                <span className={`font-display font-extrabold ${result.accepted ? 'text-emerald' : 'text-amber'}`}>{result.accepted ? 'ACCEPTED' : 'REJECTED'}</span>
                <span className="text-white font-semibold">{result.phrase ? `“${result.phrase}”` : 'no command'}</span>
                {result.label && <span className="text-slate-400">({result.label} → {result.intent})</span>}
              </div>
              {result.label && (
                <div className="grid grid-cols-3 gap-2 mt-1.5 text-slate-300">
                  <div>confidence<br /><b className="text-white">{pct(result.confidence)}</b></div>
                  <div title="per-frame log-likelihood gap to the runner-up">margin<br /><b className="text-white">{result.score_margin?.toFixed(3)}</b> <span className="text-slate-500">≥ {result.thresholds.margin.toFixed(3)}</span></div>
                  <div title="per-frame log-likelihood ratio vs. background GMM">LLR<br /><b className="text-white">{result.llr?.toFixed(3)}</b> <span className="text-slate-500">≥ {result.thresholds.llr.toFixed(3)}</span></div>
                </div>
              )}
              {!result.accepted && result.clarification && <div className="mt-1.5 text-amber">{result.clarification}</div>}
              {result.accepted && result.command && <div className="mt-1.5 text-slate-200">OMNI: {result.command.reply}</div>}
              {result.accepted && !result.executed && <div className="mt-1 text-slate-400">Recognised but not executed.</div>}
            </div>
          )}
          <div className="flex gap-2 mt-3">
            <button className="btn-neon px-3 text-[12.5px]" disabled={!result?.reply} onClick={() => result?.reply && omni.say(result.reply, result.accepted ? 'EXPLAINING' : 'WARNING')}><Volume2 size={14} /> Repeat reply</button>
            <button className="btn-neon px-3 text-[12.5px]" disabled={!omni.speaking} onClick={omni.stopSpeech}><CircleStop size={14} /> Stop speaking</button>
          </div>
          <div className="text-[11px] text-slate-500 mt-3 leading-snug">
            Low-confidence results are never executed: OMNI asks you to repeat. Accepted commands run through the same command handler as typed commands.
            The large microphone above uses the browser’s SpeechRecognition. It is only a <b className="text-amber">fallback</b> and is not the ML recognizer.
          </div>
        </div>

        {/* ---------------------------------------------------- evaluation + training samples */}
        <div className="flex flex-col gap-3 text-[12.5px]">
          <div className="rounded-xl border border-blue/30 px-3 py-2">
            <div className="text-[11px] font-display font-bold uppercase tracking-wider text-cyan/80 mb-1">Held-out evaluation {ev ? `· ${ev.dataset_kind}` : ''}</div>
            {ev ? (
              <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 text-slate-300">
                <span>Accuracy (top-1)</span><b className="text-white">{pct(ev.accuracy_argmax)}</b>
                <span>Precision when accepted</span><b className="text-white">{pct(ev.precision_among_accepted)}</b>
                <span>Rejection rate (in-vocab)</span><b className="text-white">{pct(ev.rejection_rate_in_vocab)}</b>
                <span>False accepts (out-of-vocab)</span><b className="text-white">{pct(ev.false_accept_rate_oov)}</b>
                <span>Test set</span><b className="text-white">{ev.test_in_vocab_utterances} utt · {ev.test_speakers.length} spk</b>
              </div>
            ) : <div className="text-slate-500">No evaluation yet.</div>}
          </div>

          <div className="rounded-xl border border-blue/30 px-3 py-2">
            <div className="text-[11px] font-display font-bold uppercase tracking-wider text-cyan/80 mb-1.5">Record a training sample</div>
            <div className="flex gap-2">
              <select className="neon flex-1 min-w-0 !py-1.5" value={label} onChange={e => setLabel(e.target.value)} aria-label="Command label">
                {(status?.commands ?? []).map(c => <option key={c.label} value={c.label}>{c.phrase}</option>)}
                <option value="_oov">(other phrase — not a command)</option>
              </select>
              <input className="neon w-32 !py-1.5" placeholder="speaker id" value={speaker} onChange={e => setSpeaker(e.target.value)} aria-label="Speaker id" />
            </div>
            <div className="flex items-center gap-2 mt-2">
              <button className={`btn-neon px-3 ${recording && mode === 'sample' ? 'active' : ''}`} disabled={busy && !(recording && mode === 'sample')}
                onClick={() => { if (recording && mode === 'sample') void finish(); else void begin('sample') }}>
                {recording && mode === 'sample' ? <><Square size={14} /> Stop & upload</> : phase === 'processing' && mode === 'sample' ? <><Loader2 size={14} className="animate-spin" /> Uploading…</> : <><Mic size={14} /> Record “{phraseOf(label)}”</>}
              </button>
              <span className="text-slate-400">{status ? `${status.recordings.samples} real samples · ${status.recordings.speakers.length} speakers` : ''}</span>
            </div>
            {sampleNote && <div className="mt-1.5 text-slate-300">{sampleNote}</div>}
            <div className="flex items-center gap-2 mt-2 border-t border-blue/20 pt-2">
              <button className="btn-neon px-3" disabled={job?.state === 'running' || !status?.recordings.samples} onClick={() => void train()}>
                <BrainCircuit size={14} /> Train on real samples
              </button>
              {job && <span className={job.state === 'failed' ? 'text-danger' : 'text-slate-300'}>
                {job.state === 'running' ? `${job.stage ?? 'starting'} ${job.progress != null ? `(${Math.round(100 * job.progress)}%)` : ''}`
                  : job.state === 'succeeded' ? `Trained ${job.model_id ?? ''}` : `Failed: ${job.error ?? 'see log'}`}
              </span>}
            </div>
            <div className="text-[11px] text-slate-500 mt-1.5 flex items-center gap-1"><Upload size={11} /> Samples are saved as 16 kHz mono WAV in backend/data/voice/recordings and are never sent anywhere else.</div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {(status?.commands ?? []).map(c => <span key={c.label} title={`${c.label} → ${c.executes}`} className="text-[11.5px] px-2 py-0.5 rounded-md border border-violet/35 bg-white/[.03] text-slate-200">“{c.phrase}”</span>)}
          </div>
        </div>
      </div>
    </section>
  )
}
