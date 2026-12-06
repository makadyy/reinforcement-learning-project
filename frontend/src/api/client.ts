// REST client for the OMNISTOCK API (/api/v1). Types mirror backend/app/main.py responses.
export type RobotView = {
  id: string; x: number; y: number; heading: string; status: string; anim: string;
  battery: number; battery_pct: number; carrying: boolean; last_action: string; total_reward: number;
  deliveries: number; target: { name: string; x: number; y: number } | null; task: string | null; path: number[][];
}
export type Snapshot = {
  step: number; max_steps: number; difficulty: string; seed: number;
  robots: RobotView[];
  packages: { id: string; robot_id: string; pickup: string; delivery: string; state: string; deadline: number; overdue: boolean }[];
  obstacles: { id: string; x: number; y: number; next_x: number; next_y: number }[];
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
