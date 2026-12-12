/**
 * Microphone capture for the GMM-HMM recognizer: MediaRecorder -> decodeAudioData -> OfflineAudioContext
 * resample to 16 kHz mono -> 16-bit PCM WAV. Everything happens in the browser; the WAV goes to the local backend.
 */
export const TARGET_RATE = 16000

export type MicPermission = 'granted' | 'denied' | 'prompt' | 'unsupported' | 'unknown'

export async function micPermission(): Promise<MicPermission> {
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') return 'unsupported'
  try {
    const s = await navigator.permissions?.query({ name: 'microphone' as PermissionName })
    return (s?.state as MicPermission) ?? 'unknown'
  } catch { return 'unknown' }
}

/** PCM16 mono WAV from float samples already at `rate`. */
export function encodeWav(samples: Float32Array, rate = TARGET_RATE): Blob {
  const buf = new ArrayBuffer(44 + samples.length * 2)
  const v = new DataView(buf)
  const str = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)) }
  str(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); str(8, 'WAVE')
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true)
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true)
  str(36, 'data'); v.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return new Blob([buf], { type: 'audio/wav' })
}

/** Decode any recorded container (webm/ogg/mp4) and resample to 16 kHz mono with the browser's resampler. */
export async function toWav16k(recorded: Blob): Promise<Blob> {
  const ac = new AudioContext()
  try {
    const decoded = await ac.decodeAudioData(await recorded.arrayBuffer())
    const length = Math.max(1, Math.ceil(decoded.duration * TARGET_RATE))
    const off = new OfflineAudioContext(1, length, TARGET_RATE)
    const src = off.createBufferSource()
    src.buffer = decoded              // multi-channel input is down-mixed to the 1-channel destination
    src.connect(off.destination)
    src.start()
    const rendered = await off.startRendering()
    return encodeWav(rendered.getChannelData(0), TARGET_RATE)
  } finally {
    void ac.close().catch(() => {})
  }
}

export type Recording = { stop: () => Promise<Blob>; cancel: () => void }

/** Start recording; resolves once the microphone is open. stop() returns a 16 kHz mono WAV. Auto-stops at maxMs. */
export async function startRecording(maxMs = 4000, onAutoStop?: () => void): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false, autoGainControl: true } })
  const rec = new MediaRecorder(stream)
  const chunks: Blob[] = []
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data) }
  const release = () => stream.getTracks().forEach(t => t.stop())
  const ended = new Promise<Blob>(resolve => { rec.onstop = () => { release(); resolve(new Blob(chunks, { type: rec.mimeType })) } })
  rec.start()
  const timer = window.setTimeout(() => { if (rec.state === 'recording') { rec.stop(); onAutoStop?.() } }, maxMs)
  return {
    stop: async () => {
      window.clearTimeout(timer)
      if (rec.state === 'recording') rec.stop()
      return toWav16k(await ended)
    },
    cancel: () => { window.clearTimeout(timer); rec.ondataavailable = null; if (rec.state === 'recording') rec.stop(); release() },
  }
}
