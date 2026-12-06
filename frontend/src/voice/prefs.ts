/** OMNI voice preferences, persisted per browser. */
export type Verbosity = 'all' | 'important' | 'critical' | 'off'
export type VoicePrefs = { enabled: boolean; volume: number; rate: number; verbosity: Verbosity }

const KEY = 'omnistock.voice.v1'
export const DEFAULT_PREFS: VoicePrefs = { enabled: true, volume: 0.85, rate: 172, verbosity: 'important' }

export function loadPrefs(): VoicePrefs {
  try {
    const raw = localStorage.getItem(KEY)
    return raw ? { ...DEFAULT_PREFS, ...JSON.parse(raw) } : DEFAULT_PREFS
  } catch { return DEFAULT_PREFS }
}

export function savePrefs(p: VoicePrefs) {
  try { localStorage.setItem(KEY, JSON.stringify(p)) } catch { /* private mode */ }
}

export const VERBOSITY_LABEL: Record<Verbosity, string> = {
  all: 'Chatty — task starts, progress and alerts',
  important: 'Key moments — deliveries, problems, summaries',
  critical: 'Critical only — failures and safety',
  off: 'Silent — only answers your commands',
}
