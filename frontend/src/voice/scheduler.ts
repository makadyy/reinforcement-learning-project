/**
 * Speech scheduling: decides WHETHER and WHEN an utterance is spoken. It knows nothing about the
 * simulation (commentary.ts) or about audio (the `play` callback).
 *
 *  - one utterance at a time (never overlapping audio);
 *  - priority queue: user > critical > high > normal > low; low is never spoken;
 *  - verbosity filter from the user's preferences;
 *  - per-key cooldowns + identical-text suppression (no repeated sentences);
 *  - stale utterances expire instead of being read out late;
 *  - user replies and critical alerts may interrupt routine commentary, never the other way round.
 */
import type { Verbosity } from './prefs'

export type Priority = 'user' | 'critical' | 'high' | 'normal' | 'low'
export type Mood = 'GREETING' | 'EXPLAINING' | 'WARNING' | 'CELEBRATING'
export type Utterance = {
  text: string
  priority: Priority
  mood?: Mood
  /** Semantic key for dedupe ("deliver:robot_1"). Defaults to the text. */
  key?: string
  cooldownMs?: number
  /** How long it may wait in the queue before it is stale. Defaults per priority. */
  ttlMs?: number
  /** Makes queued routine commentary (normal/high) obsolete, e.g. the end-of-episode summary. */
  supersedes?: boolean
  robot?: string | null
}
type Queued = Utterance & { at: number; seq: number }
export type SpeechLogEntry = { t: number; text: string; priority: Priority; outcome: 'spoken' | 'dropped' | 'interrupted' | 'expired'; reason?: string }

const RANK: Record<Priority, number> = { user: 4, critical: 3, high: 2, normal: 1, low: 0 }
const COOLDOWN: Record<Priority, number> = { user: 0, critical: 10_000, high: 15_000, normal: 25_000, low: 60_000 }
const TTL: Record<Priority, number> = { user: 20_000, critical: 15_000, high: 9_000, normal: 5_000, low: 0 }
const GAP_AFTER: Record<Priority, number> = { user: 250, critical: 600, high: 1_200, normal: 2_500, low: 4_000 }
const SAME_TEXT_WINDOW = 90_000
const MAX_QUEUE = 4

function allowed(p: Priority, v: Verbosity) {
  if (p === 'user') return true
  if (p === 'low') return false
  if (v === 'off') return false
  if (v === 'critical') return p === 'critical'
  if (v === 'important') return p === 'critical' || p === 'high'
  return true
}

type SchedulerOptions = {
  play: (u: Utterance, signal: AbortSignal) => Promise<void>
  verbosity: () => Verbosity
  onChange?: (speaking: Utterance | null) => void
}

export class SpeechScheduler {
  private queue: Queued[] = []
  private current: { u: Queued; abort: AbortController } | null = null
  private lastByKey = new Map<string, number>()
  private lastText = new Map<string, number>()
  private nextFreeAt = 0
  private seq = 0
  private timer: number | undefined
  readonly log: SpeechLogEntry[] = []

  private opts: SchedulerOptions
  constructor(opts: SchedulerOptions) { this.opts = opts }

  private note(u: Utterance, outcome: SpeechLogEntry['outcome'], reason?: string) {
    this.log.push({ t: Date.now(), text: u.text, priority: u.priority, outcome, reason })
    if (this.log.length > 80) this.log.shift()
  }

  enqueue(u: Utterance): boolean {
    const now = Date.now()
    if (!allowed(u.priority, this.opts.verbosity())) { this.note(u, 'dropped', 'verbosity'); return false }
    const key = u.key ?? u.text
    const norm = u.text.toLowerCase().replace(/[^a-z0-9 ]/g, '').trim()
    if (u.priority !== 'user') {
      const lastK = this.lastByKey.get(key)
      if (lastK != null && now - lastK < (u.cooldownMs ?? COOLDOWN[u.priority])) { this.note(u, 'dropped', 'cooldown'); return false }
      const lastT = this.lastText.get(norm)
      if (lastT != null && now - lastT < SAME_TEXT_WINDOW) { this.note(u, 'dropped', 'duplicate'); return false }
      if (this.queue.some(q => (q.key ?? q.text) === key) || (this.current && (this.current.u.key ?? this.current.u.text) === key)) {
        this.note(u, 'dropped', 'already queued'); return false
      }
    }
    // reserve the key now so bursts of the same event collapse into one sentence
    this.lastByKey.set(key, now); this.lastText.set(norm, now)
    const q: Queued = { ...u, at: now, seq: this.seq++ }
    if (u.priority === 'user' || u.supersedes) {   // answers / summaries make routine chatter obsolete
      const keep = (x: Queued) => u.priority === 'user' ? x.priority === 'user' : RANK[x.priority] >= RANK.critical
      this.queue.filter(x => !keep(x)).forEach(x => this.release(x, 'dropped', `superseded by ${u.key ?? u.priority}`))
      this.queue = this.queue.filter(keep)
    }
    this.queue.push(q)
    this.queue.sort((a, b) => RANK[b.priority] - RANK[a.priority] || a.seq - b.seq)
    while (this.queue.length > MAX_QUEUE) {
      // drop the OLDEST item of the lowest priority present: newer news replaces stale news
      const low = Math.min(...this.queue.map(x => RANK[x.priority]))
      const i = this.queue.findIndex(x => RANK[x.priority] === low)
      const [d] = this.queue.splice(i, 1); this.release(d, 'dropped', 'queue full (stale)')
    }
    // interrupt only if the new item clearly outranks what is playing
    if (this.current && RANK[u.priority] - RANK[this.current.u.priority] >= 2) {
      this.note(this.current.u, 'interrupted', `by ${u.priority}`)
      this.current.abort.abort()
    }
    this.pump()
    return true
  }

  /** An item that never got spoken gives its cooldown key back, so the next real occurrence is not muted. */
  private release(q: Queued, outcome: SpeechLogEntry['outcome'], reason?: string) {
    const key = q.key ?? q.text
    if (this.lastByKey.get(key) === q.at) this.lastByKey.delete(key)
    this.note(q, outcome, reason)
  }

  /** Stop everything (mute). */
  clear() {
    this.queue = []
    this.current?.abort.abort()
  }

  get busy() { return this.current != null }

  private pump() {
    window.clearTimeout(this.timer)
    if (this.current) return
    const now = Date.now()
    this.queue = this.queue.filter(q => {
      const fresh = now - q.at <= (q.ttlMs ?? TTL[q.priority])
      if (!fresh) this.release(q, 'expired')
      return fresh
    })
    const next = this.queue[0]
    if (!next) { this.opts.onChange?.(null); return }
    const wait = next.priority === 'user' || next.priority === 'critical' ? 0 : Math.max(0, this.nextFreeAt - now)
    if (wait > 0) { this.timer = window.setTimeout(() => this.pump(), wait); return }
    this.queue.shift()
    const abort = new AbortController()
    this.current = { u: next, abort }
    this.opts.onChange?.(next)
    this.opts.play(next, abort.signal)
      .then(() => { if (!abort.signal.aborted) this.note(next, 'spoken') })
      .catch(e => this.note(next, 'dropped', String(e?.message ?? e)))
      .finally(() => {
        this.current = null
        this.nextFreeAt = Date.now() + GAP_AFTER[next.priority]
        this.pump()
      })
  }
}
