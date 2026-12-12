import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { api, type AgentInfo, type Layout, type PolicyRow, type Results, type SeedSplits, type Session, type SimConfig, type SimEvent, type Snapshot, type Telemetry } from '../api/client'

type SimState = {
  connected: boolean
  status: string
  config: SimConfig | null
  episode: number
  snapshot: Snapshot | null
  session: Session | null
  events: SimEvent[]
  layout: Layout | null
  agents: AgentInfo[]
  /** GET /policies: every policy x {solo, paired} with evaluation evidence. */
  policies: PolicyRow[]
  seedSplits: SeedSplits | null
  policiesError: string | null
  results: Results | null
  /** Latest per-tick policy telemetry (HRL options / ensemble votes) and the episode it belongs to. */
  telemetry: Telemetry | null
  telemetryEpisode: number
  extensions: Record<string, { status: string; note?: string }>
  error: string | null
  selectedRobot: string
  lastActions: Record<string, string>
  /** Confirmed movement history per robot (only positions the backend reported), reset each episode. */
  trails: Record<string, number[][]>
  trailKey: string
  lastUpdate: number
}

function applySnap(p: SimState, snap: Snapshot | null | undefined, episode: number): Partial<SimState> {
  if (!snap) return {}
  const key = `${episode}:${snap.seed}`
  const reset = key !== p.trailKey || (p.snapshot != null && snap.step < p.snapshot.step)
  const trails: Record<string, number[][]> = {}
  for (const r of snap.robots) {
    const prev = reset ? [] : p.trails[r.id] ?? []
    const last = prev[prev.length - 1]
    trails[r.id] = last && last[0] === r.x && last[1] === r.y ? prev : [...prev, [r.x, r.y]].slice(-40)
  }
  return { snapshot: snap, trails, trailKey: key, lastUpdate: Date.now() }
}

/** Result of a configure call: the backend's 409 message is returned, never swallowed. */
export type ConfigureResult = { ok: true } | { ok: false; code: string | null; message: string }

type Ctx = SimState & {
  control: (a: 'start' | 'pause' | 'resume' | 'reset' | 'step') => Promise<void>
  configure: (c: Partial<SimConfig>) => Promise<ConfigureResult>
  refreshPolicies: () => Promise<void>
  selectRobot: (id: string) => void
  refreshAgents: () => Promise<void>
  clearError: () => void
}

const SimContext = createContext<Ctx | null>(null)

export function SimProvider({ children }: { children: ReactNode }) {
  const [s, setS] = useState<SimState>({
    connected: false, status: 'idle', config: null, episode: 0, snapshot: null, session: null, events: [],
    layout: null, agents: [], policies: [], seedSplits: null, policiesError: null, results: null, telemetry: null, telemetryEpisode: 0, extensions: {}, error: null, selectedRobot: 'robot_1', lastActions: {}, trails: {}, trailKey: '', lastUpdate: 0,
  })
  const wsRef = useRef<WebSocket | null>(null)

  const refreshAgents = useCallback(async () => {
    try {
      const [a, r] = await Promise.all([api.agents(), api.results()])
      setS(p => ({ ...p, agents: a.agents, results: r }))
    } catch { /* surfaced by the connection state */ }
  }, [])
  const refreshPolicies = useCallback(async () => {
    try {
      const p = await api.policies()
      setS(prev => ({ ...prev, policies: p.policies, seedSplits: p.seed_splits, policiesError: null }))
    } catch (e: any) { setS(prev => ({ ...prev, policiesError: e.message ?? String(e) })) }
  }, [])

  useEffect(() => {
    api.config().then(c => setS(p => ({ ...p, layout: c.layout, extensions: c.extensions }))).catch(() => {})
    refreshAgents()
    refreshPolicies()
    let stop = false
    let retry: number | undefined
    let wsOpen = false
    let inFlight = false
    let fails = 0
    let wsFails = 0
    // Fallback: if the WebSocket is blocked (proxy / handshake rejected), poll the REST state instead.
    // One request at a time with a timeout, and only report "offline" after several consecutive failures.
    const poll = window.setInterval(async () => {
      if (wsOpen || stop || inFlight) return
      inFlight = true
      const ctl = new AbortController()
      const to = window.setTimeout(() => ctl.abort(), 4000)
      try {
        const r = await fetch('/api/v1/simulation', { signal: ctl.signal, cache: 'no-store' })
        if (!r.ok) throw new Error()
        const m = await r.json()
        fails = 0
        setS(p => ({ ...p, connected: true, status: m.status, config: m.config, episode: m.episode, session: m.session,
                     ...applySnap(p, m.snapshot, m.episode), events: m.events ?? p.events }))
      } catch { if (++fails >= 4) setS(p => (p.connected ? { ...p, connected: false } : p)) }
      finally { window.clearTimeout(to); inFlight = false }
    }, 300)
    const connect = () => {
      const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/v1/ws`)
      wsRef.current = ws
      ws.onopen = () => { wsOpen = true; wsFails = 0; fails = 0; setS(p => ({ ...p, connected: true })) }
      ws.onclose = () => {
        wsOpen = false
        wsFails++
        // polling keeps the UI live; back off WebSocket retries so they don't compete with it
        if (!stop) retry = window.setTimeout(connect, Math.min(30000, 1500 * 2 ** Math.min(wsFails, 5)))
      }
      ws.onmessage = ev => {
        const m = JSON.parse(ev.data)
        setS(p => {
          if (m.type === 'state') {
            return { ...p, status: m.status, config: m.config, episode: m.episode, session: m.session,
                     ...applySnap(p, m.snapshot, m.episode), events: m.events ?? p.events }
          }
          if (m.type === 'tick') {
            return { ...p, ...applySnap(p, m.snapshot, m.episode), episode: m.episode, session: m.session, lastActions: m.actions,
                     telemetry: m.telemetry && Object.keys(m.telemetry).length ? m.telemetry : null, telemetryEpisode: m.episode,
                     events: [...m.events, ...p.events].slice(0, 60) }
          }
          if (m.type === 'episode_end') {
            return { ...p, session: m.session, config: m.config, events: [...m.events, ...p.events].slice(0, 60) }
          }
          return p
        })
      }
    }
    connect()
    return () => { stop = true; window.clearTimeout(retry); window.clearInterval(poll); wsRef.current?.close() }
  }, [refreshAgents, refreshPolicies])

  const control = useCallback(async (a: 'start' | 'pause' | 'resume' | 'reset' | 'step') => {
    try { await api.control(a) } catch (e: any) { setS(p => ({ ...p, error: e.message })) }
  }, [])
  const configure = useCallback(async (c: Partial<SimConfig>): Promise<ConfigureResult> => {
    try {
      const cfg = await api.configure(c)
      setS(p => ({ ...p, config: cfg }))
      // /agents reports availability for the configured robot count
      if (c.num_robots != null || c.agent != null) refreshAgents()
      return { ok: true }
    } catch (e: any) {
      setS(p => ({ ...p, error: e.message }))
      return { ok: false, code: e.code ?? null, message: e.message ?? String(e) }
    }
  }, [refreshAgents])

  return (
    <SimContext.Provider value={{
      ...s, control, configure, refreshAgents, refreshPolicies,
      selectRobot: id => setS(p => ({ ...p, selectedRobot: id })),
      clearError: () => setS(p => ({ ...p, error: null })),
    }}>
      {children}
    </SimContext.Provider>
  )
}

export function useSim() {
  const c = useContext(SimContext)
  if (!c) throw new Error('useSim outside SimProvider')
  return c
}

export const ROBOT_COLORS: Record<string, { main: string; glow: string; label: string; short: string }> = {
  robot_1: { main: '#18e7ff', glow: '#3478ff', label: 'Robot #1', short: 'R1' },
  robot_2: { main: '#c45cff', glow: '#ee4ddb', label: 'Robot #2', short: 'R2' },
}
export const fmt = (v: number | null | undefined, d = 1, suffix = '') => (v == null ? '—' : `${v.toFixed(d)}${suffix}`)
export const pct = (v: number | null | undefined) => (v == null ? '—' : `${(100 * v).toFixed(1)}%`)
