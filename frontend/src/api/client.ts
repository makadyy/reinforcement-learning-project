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
  /** Adaptive-difficulty controller state; null when adaptive difficulty is off. */
  adaptive?: AdaptiveState | null
  /** e.g. "Difficulty set to hard; it takes effect from the next episode." */
  config_notice?: string | null
  online_lineage?: OnlineLineage | null
}
export type LoadedPolicy = {
  agent: string; label: string; encoder: string; online_child: boolean
  family?: string | null; num_robots?: number
  checkpoint_id?: string | null; policy_pair_id?: string | null
  /** SHA-256 of the FROZEN PARENT checkpoint files (runtime weights may differ for an online child). */
  sha256_by_robot?: Record<string, string> | null
  certified_baseline?: boolean
  training_seed?: number | null; training_episodes?: number | null; online_child_id?: string | null
  runtime_weights?: 'frozen_checkpoint' | 'online_child'
  child_updates?: number; child_fingerprint?: string | null; parent_fingerprint?: string | null
  /** Measured: true only when the child's live Q fingerprint equals the frozen parent's. */
  weights_identical_to_parent?: boolean
}
export type OnlineLineage = {
  child_id: string; parent_checkpoint: string; parent_checkpoint_id: string | null; parent_sha256?: string | null
  parent_sha256_by_robot?: Record<string, string> | null; algorithm?: string | null; num_robots: number
  created_at_utc: string; episodes: number; updates: number; last_saved_at_utc?: string; last_saved_paths?: string[]
}
export type AdaptiveRolling = { episodes: number; success_rate: number | null; avg_reward: number | null; completion: number | null }
export type AdaptiveState = {
  current: string; pending_next: string | null; rolling: AdaptiveRolling; cooldown_remaining: number
  min_observations: number; window: number
  last_decision: { current: string; next: string | null; reason: string; rolling: AdaptiveRolling } | null
  transitions: { from: string; to: string; reason: string; rolling: AdaptiveRolling }[]
  thresholds: { up_success: number; up_completion: number; down_success: number; down_completion: number }
  applies: string
}
/** Per-tick policy telemetry from the WebSocket "tick" message. */
export type EnsembleTelemetry = { strategy: string | null; member_actions: (string | null)[]; action: string; unseen_state: boolean }
export type HrlTelemetry = {
  option: string; option_step: number; manager_state: number; last_termination: string | null
  options_started: number; manager_updates: number; worker_updates: number
}
export type Telemetry = { ensemble?: Record<string, EnsembleTelemetry>; hrl?: Record<string, HrlTelemetry> }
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
export type EvaluationStatus = 'final_holdout' | 'promotion_gate' | 'development' | 'not_evaluated' | 'none'
/** One (policy, robot count) variant from the backend model registry. */
export type Variant = {
  available: boolean; reason: string | null; checkpoint_id: string | null; encoder: string | null; family: string
  sha256_by_robot: Record<string, string> | null; certified_baseline: boolean
  online_learning_supported: boolean; adaptive_difficulty_supported: boolean; evaluation_status: EvaluationStatus | string
}
export type AgentInfo = {
  id: string; label: string; family?: string
  /** Available for the CURRENT config.num_robots. Use variants[n] for other robot counts. */
  trained: boolean; reason: string | null
  encoder?: string | null; online_learning_supported?: boolean; adaptive_difficulty_supported?: boolean
  checkpoint?: Partial<GuidedCheckpointMeta> & { members?: Record<string, { checkpoint_id: string; sha256_by_robot: Record<string, string>; encoder: string }>; strategy?: string; options_version?: string }
  supported_robot_counts?: number[]
  /** Set when the policy only runs with this many robots. */
  required_num_robots?: number | null
  variants?: Record<string, Variant>
  evaluation_status?: EvaluationStatus | string
  /** legacy fields (no longer sent by the registry-driven API) */
  q_table_size?: number | null; episodes?: number | null
}
/** Variant of a policy for a robot count, or null when the backend did not report it. */
export const variantOf = (a: AgentInfo | PolicyRow | undefined, n: number): Variant | null => a?.variants?.[String(n)] ?? null

/** GET /policies evaluation level (compact_rl.summarize / guided_rl.evaluate). Fields are optional per family. */
export type PolicyEvalLevel = {
  n: number; team_count: number; team: number; team_ci95?: [number, number]
  robot_1_count?: number; robot_1?: number; robot_1_ci95?: [number, number]
  robot_2_count?: number; robot_2?: number; robot_2_ci95?: [number, number]
  avg_return?: number; throughput_deliveries_per_100_steps?: number; collisions?: number; deadlock_episodes?: number
  energy_failures?: number; idle_ticks_per_episode?: number; reservation_conflicts_resolved?: number; mean_steps?: number
  fairness_gap_pp?: number | null; advice_agreement?: number; delivery_completion?: number
}
export type PolicyEvalReport = { seed_start: number; episodes_per_level: number; levels: Partial<Record<'easy' | 'medium' | 'hard', PolicyEvalLevel>> }
export type PolicyEvaluation = {
  evaluation_kind: string | null; checkpoint_id: string | null
  development?: PolicyEvalReport | null; promotion_gate?: PolicyEvalReport | null; final?: PolicyEvalReport | null
  development_binding?: ReportBinding | null; promotion_gate_binding?: ReportBinding | null; final_binding?: ReportBinding | null
}
export type PolicyVariant = Variant & { evaluation?: PolicyEvaluation }
export type PolicyRow = { id: string; label: string; family: string; supported_robot_counts: number[]; variants: Record<string, PolicyVariant> }
export type SeedSplits = { schema_version: number; description: string; splits: Record<string, { start: number; per_level: number; use: string }> }

/* ---------------------------------------------------------------- training jobs (backend processes) */
export type TrainRequest = {
  kind: 'train'; family: 'compact' | 'hrl'; algorithm?: 'q_learning' | 'sarsa' | 'expected_sarsa'
  num_robots: 1 | 2; episodes: number; seed: number; alpha: number; gamma: number; schedule: string
}
export type EvalSplit = 'development' | 'promotion_gate' | 'final_holdout_v2'
export type EvalRequest =
  | { kind: 'evaluate'; family?: 'compact' | 'hrl'; checkpoint: string; split: EvalSplit }
  | { kind: 'evaluate'; ensemble: 'q_average' | 'majority_vote'; members: string[]; split: EvalSplit }
export type JobStatus = 'queued' | 'running' | 'paused' | 'succeeded' | 'failed' | 'cancelled'
export type JobEpisode = { episode?: number; done: number; total: number; success: boolean | number; return: number; difficulty?: string; q_rows?: number; elapsed_s?: number; [k: string]: any }
export type TrainingJob = {
  id: string; request: Record<string, any> & { kind: 'train' | 'evaluate' }; status: JobStatus
  created_at: string; started_at?: string | null; finished_at?: string | null; error?: string | null
  result?: { checkpoint_dir: string; meta: Record<string, any> } | { report: string; summary: Record<string, { team_count: number; n: number; team_ci95: [number, number] }> } | null
  progress: { done: number; total: number | null; last: JobEpisode | null; curve: { episode: number; success_rate: number; avg_return: number }[]; recent: JobEpisode[] }
  events: { event: string; path?: string; elapsed_s?: number }[]
  log_tail: string
}
export type Candidate = { name: string; path: string; algorithm: string | null; encoder: string | null; num_robots: number; training_episodes: number | null; training_seed: number | null; reports: string[] }
export type PromoteRequest = {
  policy_id: string; num_robots: 1 | 2; checkpoint: string; development_report: string; promotion_gate_report: string
  final_report?: string; confirm: boolean
}
export type PromoteResult = { eligible: boolean; promoted: boolean; reasons: string[]; manifest?: Record<string, any> }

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

/** Error carrying the backend's {detail:{code,message}} (e.g. 409 VARIANT_UNAVAILABLE). */
export class ApiError extends Error {
  status: number
  code: string | null
  constructor(message: string, status: number, code: string | null) { super(message); this.status = status; this.code = code }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(API + path, { headers: { 'Content-Type': 'application/json' }, ...init })
  if (!r.ok) {
    const body = await r.json().catch(() => ({}))
    const d = body?.detail
    const msg = typeof d === 'string' ? d : d?.message ?? (Array.isArray(d) ? d.map((x: any) => x?.msg).filter(Boolean).join('; ') : null)
    throw new ApiError(msg || `Request failed (${r.status})`, r.status, d?.code ?? null)
  }
  return r.json()
}
const post = (body: unknown) => ({ method: 'POST', body: JSON.stringify(body) })

export const api = {
  config: () => req<{ layout: Layout; extensions: Record<string, { status: string; note?: string }> }>('/config'),
  agents: () => req<{ agents: AgentInfo[] }>('/agents'),
  policies: () => req<{ policies: PolicyRow[]; seed_splits: SeedSplits }>('/policies'),
  results: () => req<Results>('/results'),
  configure: (c: Partial<SimConfig>) => req<SimConfig>('/simulation/configure', post(c)),
  control: (a: 'start' | 'pause' | 'resume' | 'reset' | 'step') => req<any>(`/simulation/${a}`, { method: 'POST' }),
  command: (text: string) => req<{ reply: string; action: string | null; intent?: string | null; ui?: UiCommand | null }>('/assistant/command', post({ text })),
  report: (reportId?: string) => req<PerformanceReport>(`/report${reportId ? `?report_id=${encodeURIComponent(reportId)}` : ''}`),
  reports: (limit = 30) => req<{ reports: SavedReportSummary[]; count: number }>(`/reports?limit=${limit}`),
  commands: () => req<{ commands: { name: string; group: string; examples: string[] }[] }>('/assistant/commands'),
  jobs: () => req<{ jobs: TrainingJob[]; max_running: number; note?: string }>('/training/jobs'),
  job: (id: string) => req<TrainingJob>(`/training/jobs/${encodeURIComponent(id)}`),
  submitJob: (r: TrainRequest | EvalRequest) => req<TrainingJob>('/training/jobs', post(r)),
  controlJob: (id: string, action: 'pause' | 'resume' | 'cancel') => req<TrainingJob>(`/training/jobs/${encodeURIComponent(id)}/${action}`, { method: 'POST' }),
  candidates: () => req<{ candidates: Candidate[] }>('/training/candidates'),
  promote: (r: PromoteRequest) => req<PromoteResult>('/training/promote', post(r)),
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
    /** loaded_policy identity captured when the episode started (parent/child lineage). */
    policy?: LoadedPolicy | null
    /** Present only if the backend recorded per-tick telemetry for this episode. */
    telemetry?: Telemetry | null
    num_robots?: number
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

export type LiveMatch = true | false | 'online_child' | null

/**
 * Compare the live sim's loaded policy with a checkpoint's files.
 *  true           runtime weights ARE the frozen checkpoint and every robot's SHA-256 matches
 *  false          a different checkpoint (parent SHA differs)
 *  'online_child' the parent files match but the sim runs an online-learning child: never an exact match
 *  null           not comparable (other policy, nothing loaded yet)
 */
export function liveMatch(meta: { sha256_by_robot?: Record<string, string> | null } | null | undefined, loaded: LoadedPolicy | null | undefined,
  agentId = 'expected_sarsa_guided'): LiveMatch {
  const want = meta?.sha256_by_robot
  if (!want || !loaded || loaded.agent !== agentId || !loaded.sha256_by_robot) return null
  const keys = Object.keys(want)
  const parentMatches = keys.length > 0 && keys.every(r => loaded.sha256_by_robot?.[r] === want[r])
    && Object.keys(loaded.sha256_by_robot).length === keys.length
  if (!parentMatches) return false
  const child = loaded.runtime_weights === 'online_child' || loaded.online_child
  if (child) return 'online_child'
  // An exact match is claimed only when the backend says the runtime weights are the frozen files.
  return loaded.runtime_weights === 'frozen_checkpoint' ? true : null
}

/** "online child of ft51b · 42 updates · weights differ (measured)" — only measured claims. */
export function onlineChildText(p: LoadedPolicy): string {
  const ups = p.child_updates
  const u = ups == null ? 'update count not recorded' : `${ups.toLocaleString()} update${ups === 1 ? '' : 's'}`
  const w = p.child_fingerprint == null ? 'weight identity not measured'
    : p.weights_identical_to_parent ? 'weights identical to parent (measured)' : 'weights differ from parent (measured)'
  return `online child${p.online_child_id ? ` ${p.online_child_id}` : ''} of ${p.checkpoint_id ?? 'unknown checkpoint'} · ${u} · ${w}`
}

/** One-line identity of the loaded policy: checkpoint (frozen) or online-child lineage. */
export function policyIdentityText(p: LoadedPolicy | null | undefined): string {
  if (!p) return 'no policy loaded yet'
  const head = `${p.label} · ${p.num_robots === 1 ? 'solo' : p.num_robots === 2 ? 'paired' : '?'} · ${p.encoder}`
  return p.runtime_weights === 'online_child' || p.online_child ? `${head} · ${onlineChildText(p)}` : `${head} · frozen checkpoint ${p.checkpoint_id ?? '—'}`
}
