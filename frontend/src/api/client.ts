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
  /** Identity of the policy the running/last episode actually loaded (backend source of truth). */
  loaded_policy?: LoadedPolicy | null
}
export type LoadedPolicy = {
  agent: string; label: string; encoder: string; online_child: boolean
  checkpoint_id?: string; policy_pair_id?: string | null; sha256_by_robot?: Record<string, string>
  training_seed?: number; training_episodes?: number; online_child_id?: string | null
}
export type SimConfig = {
  agent: string; difficulty: string; num_robots: number; speed: number; online_learning: boolean; adaptive_difficulty: boolean;
}
export type Layout = {
  width: number; height: number; shelves: number[][];
  pickups: { id: string; x: number; y: number }[]; deliveries: { id: string; x: number; y: number }[];
  chargers: { id: string; x: number; y: number }[]; robot_starts: Record<string, number[]>; patrols: Record<string, number[][]>;
}
export type GuidedCheckpointMeta = {
  checkpoint_id: string; policy_pair_id: string | null; algorithm: string; encoder: string; layout_id: string; task_allocation: string
  training_seed: number; training_episodes: number; alpha: number; gamma: number
  q_table_size_by_robot: Record<string, number>; sha256_by_robot: Record<string, string>; legacy_unpaired_metadata: boolean
}
export type AgentInfo = {
  id: string; label: string; trained: boolean; q_table_size: number | null; episodes: number | null; reason: string | null
  encoder?: string; online_learning_supported?: boolean; checkpoint?: GuidedCheckpointMeta
  /** Set when the policy only runs with this many robots (the guided pair needs 2). */
  required_num_robots?: number | null
}
/** One level of guided_rl.evaluate(): exact counts, rates and Wilson 95% intervals. */
export type GuidedEvalLevel = {
  n: number; team_count: number; robot_1_count: number; robot_2_count: number
  team: number; robot_1: number; robot_2: number
  team_ci95?: [number, number]; robot_1_ci95?: [number, number]; robot_2_ci95?: [number, number]
  advice_agreement?: number; fairness_gap_pp?: number; delivery_completion?: number
  quality_totals?: Record<string, number>; failures?: Record<string, number>
}
export type GuidedArtifacts = {
  status: 'ok' | 'partial' | 'unavailable'; errors: string[]
  checkpoint: { available: boolean; reason: string | null; meta: GuidedCheckpointMeta | null }
  manifest: { checkpoint_id: string; evaluation_kind?: string; evaluation_report_path?: string; training_history_path?: string; verification_report_path?: string } | null
  training_history: { episode: number; difficulty: string; epsilon: number; success: boolean; agreement: number }[] | null
  evaluation: GuidedEvalReport | null
  /** How the evaluation report is tied to the active model files. */
  evaluation_binding: ReportBinding | null
  verification: GuidedEvalReport | null
  verification_binding: ReportBinding | null
  /** Training is CLI-only; the UI never starts it. */
  training_mode: { ui_can_train: false; how: string }
}
export type ReportBinding = { status: 'sha256_verified' | 'pre_binding_report' | 'rejected'; note: string }
export type GuidedEvalReport = {
  checkpoint: string; seed_start: number; episodes_per_level: number; seed_split?: string
  checkpoint_identity?: { sha256_by_robot: Record<string, string> }
  levels: Record<string, GuidedEvalLevel>
}
export type Results = { training_curves: any; evaluation: any; legacy_encoder?: string; guided_rl?: GuidedArtifacts }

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
  results: () => req<Results>('/results'),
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
  evaluation: { suite: string; difficulty: string; rows: EvalRow[]; best: EvalRow | null; current: EvalRow | null; encoder?: string; legacy?: boolean } | null
  /** Active se-2.1-guided checkpoint facts; never mixed into the legacy evaluation rows. */
  guided?: GuidedReportBlock | null
  observations: ReportInsight[]
  recommendations: { text: string; evidence: string; section: string | null }[]
}

export type GuidedReportBlock = {
  available: boolean; reason?: string | null; encoder?: string | null; checkpoint_id?: string | null
  sha256_by_robot?: Record<string, string> | null; evaluation_kind?: string | null
  evaluation_binding?: ReportBinding | null; seed_start?: number | null; episodes_per_level?: number | null
  difficulty?: string; level?: GuidedEvalLevel | null
  episode_used_guided?: boolean; episode_policy?: LoadedPolicy | null
  episode_matches_active_checkpoint?: boolean | null
}

/** true/false when the live sim's loaded guided Q-tables do/don't match the displayed checkpoint; null if not comparable. */
export function liveMatch(meta: GuidedCheckpointMeta | null | undefined, loaded: LoadedPolicy | null | undefined): boolean | null {
  if (!meta || !loaded || loaded.agent !== 'expected_sarsa_guided' || !loaded.sha256_by_robot) return null
  return ['robot_1', 'robot_2'].every(r => loaded.sha256_by_robot?.[r] === meta.sha256_by_robot[r])
}
