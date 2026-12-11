// REST client for the OMNISTOCK API (/api/v1). Types mirror backend/app/main.py responses.
export type RobotView = {
  id: string; x: number; y: number; heading: string; status: string; anim: string;
  battery: number; battery_pct: number; carrying: boolean; last_action: string; total_reward: number;
  deliveries: number; target: { name: string; x: number; y: number } | null;
  navigation_target?: { name: string; x: number; y: number } | null; task: string | null;
  failure_reason?: string | null; failure_step?: number | null; failure_position?: number[] | null;
  no_progress_steps?: number;
}
export type Snapshot = {
  step: number; max_steps: number; difficulty: string; seed: number;
  robots: RobotView[];
  packages: { id: string; robot_id: string; pickup: string; delivery: string; state: string; deadline: number; overdue: boolean }[];
  obstacles: { id: string; x: number; y: number; next_x: number; next_y: number; cargo_state: 'empty' | 'loading' | 'loaded' | 'unloading' }[];
  blocked: number[][];
  chargers: { id: string; x: number; y: number; online: boolean }[];
  team_reward: number;
}
export type SimEvent = { time: string; type: string; message: string; robot_id?: string | null }
export type Session = {
  source: string; episodes: number; success_rate: number | null; robot_success_rate: number | null;
  avg_reward: number | null; deliveries: number; online_updates: number;
}
export type SimConfig = {
  agent: string; difficulty: string; num_robots: number; speed: number; online_learning: boolean; adaptive_difficulty: boolean;
}
export type Layout = {
  width: number; height: number; shelves: number[][];
  pickups: { id: string; x: number; y: number }[]; deliveries: { id: string; x: number; y: number }[];
  chargers: { id: string; x: number; y: number }[]; robot_starts: Record<string, number[]>; patrols: Record<string, number[][]>;
}
export type AgentInfo = { id: string; label: string; trained: boolean; q_table_size: number | null; episodes: number | null; reason: string | null }

const API = '/api/v1'

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(API + path, { headers: { 'Content-Type': 'application/json' }, ...init })
  if (!r.ok) {
    const body = await r.json().catch(() => ({}))
    throw new Error(body?.detail?.message ?? `Request failed (${r.status})`)
  }
  return r.json()
}

export const api = {
  config: () => req<{ layout: Layout; extensions: Record<string, { status: string; note?: string }> }>('/config'),
  agents: () => req<{ agents: AgentInfo[] }>('/agents'),
  results: () => req<{ training_curves: any; evaluation: any }>('/results'),
  configure: (c: Partial<SimConfig>) => req<SimConfig>('/simulation/configure', { method: 'POST', body: JSON.stringify(c) }),
  control: (a: 'start' | 'pause' | 'resume' | 'reset' | 'step') => req<any>(`/simulation/${a}`, { method: 'POST' }),
  command: (text: string) => req<{ reply: string; action: string | null; intent?: string | null; ui?: UiCommand | null }>('/assistant/command', { method: 'POST', body: JSON.stringify({ text }) }),
  report: (reportId?: string) => req<PerformanceReport>(`/report${reportId ? `?report_id=${encodeURIComponent(reportId)}` : ''}`),
  reports: (limit = 30) => req<{ reports: SavedReportSummary[]; count: number }>(`/reports?limit=${limit}`),
  commands: () => req<{ commands: { name: string; group: string; examples: string[] }[] }>('/assistant/commands'),
}

/** What a voice/text command asks the UI to show (from POST /assistant/command). */
export type UiCommand = {
  route?: string
  robot?: string
  panel?: 'inspector' | 'events' | 'minimap' | 'commands'
  view?: 'cinematic' | 'hero' | 'top' | 'focus'
  zoom?: 'in' | 'out'
  reset_camera?: boolean
  fullscreen?: boolean
}

export type SavedReportSummary = {
  report_id: string; episode: number; finished_at: string; agent: string; agent_label: string;
  difficulty: string; seed: number; success: boolean; team_reward: number;
  packages_delivered: number; packages_total: number; steps: number; persisted: boolean;
  robots: { id: string; status: string; failure_reason: string | null; deliveries: number; battery_end: number }[];
}

/** GET /report — built by backend/app/services/reporting.py from recorded episode data only. */
export type ReportInsight = { kind: 'observation' | 'conclusion'; text: string; severity: 'good' | 'info' | 'warning' | 'critical'; section: string | null }
export type ReportRobot = {
  id: string; status: string; deliveries: number; packages: number; pickups: number; overdue: number; reward: number
  collisions: number; yielded_moves: number; invalid_actions: number; active_steps: number; moves: number; waits: number; charge_steps: number
  actions: Record<string, number>; battery_start: number; battery_end: number; battery_min: number; energy_consumed: number; energy_charged: number; battery_net_change_pct: number
  longest_stall: number; failure_reason: string | null; failure_step: number | null; failure_position: number[] | null
  trajectory: { step: number; x: number; y: number; status: string; battery_pct: number; action: string | null;
    task: string | null; carrying: boolean; target: any; navigation_target?: any; no_progress_steps?: number }[]
}
export type EvalRow = { agent: string; label: string; success_rate: number; robot_success_rate: number; avg_reward: number; avg_deliveries: number; avg_steps: number; episodes: number; outcomes?: Record<string, number> }
export type PerformanceReport = {
  available: boolean; generated_at: string; message?: string; source?: string
  episode: {
    report_id?: string; persisted?: boolean; persistence_pending?: boolean; persistence_error?: string;
    episode: number; finished_at: string; wall_seconds: number; agent: string; agent_label: string; difficulty: string; seed: number
    online_learning: boolean; adaptive_difficulty: boolean; steps: number; max_steps: number; success: boolean; team_reward: number
    packages_total: number; packages_delivered: number; packages_overdue: number
    packages: Snapshot['packages']; robots: ReportRobot[]; events: Record<string, number>
    timeline: { step: number; type: string; message: string; robot_id: string | null }[]
  }
  summary: { text: string; speech: string; success: boolean }
  overview: { agent: string; difficulty: string; seed: number; robots: number; online_learning: boolean; adaptive_difficulty: boolean; max_steps: number; wall_seconds: number }
  kpis: { delivery_rate: number | null; team_reward: number; steps: number; max_steps: number; step_share: number | null; robots_finished: number; robots: number
    collisions: number; energy_consumed: number; energy_charged: number; battery_net_change_pct: number; energy_per_delivery: number | null; overdue: number }
  history: { episode: number; team_reward: number; success: boolean; delivered: number; total: number; steps: number; difficulty: string; agent: string }[]
  session: Session
  training: { episodes: number; difficulty: string; live_agent: string | null; agents: Record<string, { label: string; first: any; last: any; best_success: number }> } | null
  evaluation: { suite: string; difficulty: string; rows: EvalRow[]; best: EvalRow | null; current: EvalRow | null } | null
  observations: ReportInsight[]
  recommendations: { text: string; evidence: string; section: string | null }[]
}
