/** MFCC + GMM-HMM voice API (backend/app/api/voice_routes.py). Audio is posted to the local backend only. */
import type { UiCommand } from './client'

const VOICE_API = '/api/v1/voice'

export type VoiceCommandInfo = { label: string; phrase: string; intent: string; group: string; executes: string }
export type VoiceEvalSummary = {
  dataset_kind: string; evaluated_on: string; split_strategy: string; test_in_vocab_utterances: number
  test_speakers: string[]; accuracy_argmax: number | null; accuracy_accepted_correct_over_all: number | null
  precision_among_accepted: number | null; rejection_rate_in_vocab: number | null
  wrong_accept_rate_in_vocab: number | null; test_oov_utterances: number; false_accept_rate_oov: number | null
}
export type TrainJob = { job_id: string; state: 'running' | 'succeeded' | 'failed'; stage?: string; progress?: number; model_id?: string; error?: string; log_tail?: string[] }
export type VoiceStatus = {
  recognizer: string; model_loaded: boolean; model_id: string | null; model_error: string | null
  dataset_kind: string | null; disclaimer: string | null; eval_summary: VoiceEvalSummary | null
  thresholds: { margin: number; llr: number } | null; commands: VoiceCommandInfo[]
  recordings: { dataset_kind: string; samples: number; speakers: string[]; per_label: Record<string, number> }
  training_job: TrainJob | null; audio_policy: string
}
export type CommandReply = { reply: string; action: string | null; intent?: string | null; ui?: UiCommand | null }
export type RecognizeResult = {
  label: string | null; phrase: string | null; intent: string | null; confidence: number
  score_margin: number | null; llr: number | null; frames: number; accepted: boolean
  top: { label: string; phrase: string; avg_loglik: number; posterior: number }[]
  thresholds: { margin: number; llr: number }; clarification?: string; error?: string
  model_id: string; dataset_kind: string; executed: boolean; command: CommandReply | null; reply: string
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(VOICE_API + path, init)
  if (!r.ok) {
    const body = await r.json().catch(() => ({}))
    throw new Error(body?.detail?.message ?? `Request failed (${r.status})`)
  }
  return r.json()
}

function wavForm(wav: Blob, fields: Record<string, string> = {}) {
  const f = new FormData()
  for (const [k, v] of Object.entries(fields)) f.append(k, v)
  f.append('wav', wav, 'command.wav')
  return f
}

export const voiceApi = {
  status: () => call<VoiceStatus>('/status'),
  recognize: (wav: Blob, execute = true) => call<RecognizeResult>('/recognize', { method: 'POST', body: wavForm(wav, { execute: String(execute) }) }),
  addSample: (wav: Blob, label: string, speaker: string) => call<{ sample: { id: string; path: string }; recordings: VoiceStatus['recordings'] }>('/samples', { method: 'POST', body: wavForm(wav, { label, speaker }) }),
  train: (data: 'real' | 'synthetic' = 'real') => call<{ job_id: string; state: string }>('/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ data }) }),
  trainStatus: (jobId: string) => call<TrainJob>(`/train/${encodeURIComponent(jobId)}`),
}
