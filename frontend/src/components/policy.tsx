/* Shared policy / simulation-config UI. Every value shown here comes from the backend:
   GET /agents (registry variants), the live session (loaded_policy, adaptive, config_notice)
   and the WebSocket tick telemetry. Nothing is computed or defaulted client-side. */
import { useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { onlineChildText, variantOf, type AdaptiveState, type AgentInfo, type LoadedPolicy, type Telemetry, type Variant } from '../api/client'
import { pct, ROBOT_COLORS, useSim, type ConfigureResult } from '../stores/sim'
import { ALGO_COLORS } from './charts'
import { Chip } from './ui'

export const ROBOT_COUNT_LABEL: Record<number, string> = { 1: 'solo (1 robot)', 2: 'paired (2 robots)' }
export const EVAL_LABEL: Record<string, string> = {
  final_holdout: 'final held-out', promotion_gate: 'promotion gate', development: 'development', not_evaluated: 'not evaluated', none: 'no variant',
}
export const FAMILY_LABEL: Record<string, string> = { guided: 'guided', compact: 'compact', ensemble: 'ensemble', hrl: 'hierarchical', legacy: 'legacy se-1.3' }

/** Small "Solo ✓ / Paired ✗" availability chip for one variant. */
export function VariantChip({ n, v }: { n: number; v: Variant | null }) {
  const ok = !!v?.available
  return (
    <span title={ok ? `${ROBOT_COUNT_LABEL[n]}: ${v?.checkpoint_id ?? ''}` : v?.reason ?? 'not reported by the API'}
      className={`text-[10.5px] font-display font-bold px-1.5 py-[1px] rounded border ${ok ? 'text-emerald border-emerald/50 bg-emerald/10' : 'text-slate-500 border-slate-600/50'}`}>
      {n === 1 ? 'SOLO' : 'PAIRED'} {ok ? '✓' : '✗'}
    </span>
  )
}

export function EvalChip({ status }: { status: string | null | undefined }) {
  if (!status) return null
  const tone = status === 'final_holdout' ? 'green' : status === 'promotion_gate' ? 'blue' : status === 'development' ? 'amber' : 'red'
  return <Chip tone={tone as any} className="!py-0 !px-1.5 !text-[10.5px]">{EVAL_LABEL[status] ?? status}</Chip>
}

/** Inline error/notice line. */
export function Notice({ tone, children }: { tone: 'error' | 'info' | 'warn'; children: ReactNode }) {
  const c = tone === 'error' ? 'border-danger/50 bg-danger/[.08] text-rose-100' : tone === 'warn' ? 'border-amber/50 bg-amber/[.07] text-amber' : 'border-cyan/40 bg-cyan/[.06] text-cyan'
  return <div className={`rounded-lg border px-2.5 py-1.5 text-[12px] leading-snug ${c}`}>{children}</div>
}

function useConfigure() {
  const { configure } = useSim()
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const run = async (c: Parameters<typeof configure>[0]): Promise<ConfigureResult> => {
    setBusy(true)
    const r = await configure(c)
    setBusy(false)
    setErr(r.ok ? null : `${r.code ? `${r.code}: ` : ''}${r.message}`)
    return r
  }
  return { run, err, busy, clear: () => setErr(null) }
}

/* ================================================================ policy list (full) */
function PolicyRowButton({ a, n, current, onPick, busy }: { a: AgentInfo; n: number; current: boolean; onPick: (agent: string, robots: number) => void; busy: boolean }) {
  const v = variantOf(a, n)
  const other = n === 1 ? 2 : 1
  const vo = variantOf(a, other)
  const ok = !!v?.available
  const color = ALGO_COLORS[a.id] ?? '#7fb4ff'
  return (
    <div className={`rounded-xl border px-3 py-2 transition-colors ${current ? 'border-cyan bg-blue/25 shadow-[0_0_14px_rgba(24,231,255,.25)]' : ok ? 'border-blue/30 bg-white/[.02]' : 'border-slate-700/50 bg-white/[.01]'}`}>
      <div className="flex items-center gap-2 flex-wrap">
        <button disabled={!ok || current || busy} onClick={() => onPick(a.id, n)} title={ok ? `Run ${a.label} ${ROBOT_COUNT_LABEL[n]}` : v?.reason ?? undefined}
          className={`font-display font-bold text-[14px] text-left ${ok ? 'hover:underline' : 'cursor-not-allowed opacity-60'}`} style={{ color: ok ? color : '#7b8bb5' }}>
          {a.label}
        </button>
        {current && <span className="text-[10px] font-display font-bold text-cyan border border-cyan/50 rounded px-1">SELECTED</span>}
        <span className="ml-auto flex items-center gap-1"><VariantChip n={1} v={variantOf(a, 1)} /><VariantChip n={2} v={variantOf(a, 2)} /></span>
      </div>
      <div className="text-[11.5px] text-slate-400 mt-1 flex flex-wrap gap-x-3 gap-y-0.5 items-center">
        <span>{FAMILY_LABEL[a.family ?? ''] ?? a.family ?? '—'}</span>
        {ok ? <>
          <span>encoder <b className="text-slate-200">{v?.encoder ?? '—'}</b></span>
          <span>checkpoint <b className="text-slate-200">{v?.checkpoint_id ?? '—'}</b></span>
          <EvalChip status={v?.evaluation_status} />
          <span>{v?.online_learning_supported ? 'online learning ✓' : 'online learning ✗'}</span>
          {v?.certified_baseline && <Chip tone="green" className="!py-0 !px-1.5 !text-[10.5px]">certified baseline</Chip>}
        </> : <span className="text-slate-500">Unavailable for {ROBOT_COUNT_LABEL[n]}: {v?.reason ?? 'not reported by the API'}</span>}
      </div>
      {!ok && vo?.available && (
        <button className="btn-neon !py-0.5 !px-2 !text-[11.5px] mt-1.5" disabled={busy} onClick={() => onPick(a.id, other)}>
          Run {ROBOT_COUNT_LABEL[other]} instead (explicit switch)
        </button>
      )}
    </div>
  )
}

/** Robot-count buttons: disabled (with the backend reason) when the selected policy has no validated variant. */
function RobotCount({ agent, value, onPick, busy }: { agent: AgentInfo | undefined; value: number; onPick: (n: number) => void; busy: boolean }) {
  return (
    <div>
      <div className="grid grid-cols-2 gap-1.5">
        {[1, 2].map(n => {
          const v = variantOf(agent, n)
          const ok = !!v?.available
          return (
            <button key={n} className={`btn-neon !py-1.5 !text-[12.5px] ${value === n ? 'active' : ''}`} disabled={!ok || busy || value === n}
              title={ok ? undefined : v?.reason ?? 'not reported by the API'} onClick={() => onPick(n)}>
              {n === 1 ? '1 robot · solo' : '2 robots · paired'}
            </button>
          )
        })}
      </div>
      {[1, 2].filter(n => n !== value && !variantOf(agent, n)?.available).map(n => (
        <div key={n} className="text-[11px] text-slate-500 mt-1">{n === 1 ? '1 robot' : '2 robots'} unavailable for {agent?.label ?? 'this policy'}: {variantOf(agent, n)?.reason ?? 'not reported by the API'}</div>
      ))}
    </div>
  )
}

/* ================================================================ adaptive difficulty status */
export function AdaptiveStatus({ a, compact = false }: { a: AdaptiveState | null | undefined; compact?: boolean }) {
  const { config } = useSim()
  if (!config?.adaptive_difficulty) return <div className="text-[12px] text-slate-500">Adaptive difficulty is off.</div>
  if (!a) return <div className="text-[12px] text-slate-500">Adaptive difficulty is on; the backend has not reported controller state yet.</div>
  const r = a.rolling
  return (
    <div className="flex flex-col gap-1.5 text-[12px]">
      <div className="flex flex-wrap gap-x-3 gap-y-1 items-center">
        <span className="text-slate-400">current <b className="text-white capitalize">{a.current}</b></span>
        <span className="text-slate-400">pending next <b className={a.pending_next ? 'text-amber capitalize' : 'text-slate-300'}>{a.pending_next ?? 'none'}</b></span>
        <span className="text-slate-400">cooldown <b className="text-white">{a.cooldown_remaining}</b> ep</span>
      </div>
      {a.pending_next && <Notice tone="warn">Difficulty adjustment detected. It will take effect in the next episode.</Notice>}
      <div className={`grid ${compact ? 'grid-cols-2' : 'grid-cols-4'} gap-1.5`}>
        {[['Window', `${r.episodes}/${a.window} ep (min ${a.min_observations})`], ['Success', pct(r.success_rate)], ['Completion', pct(r.completion)],
          ['Avg reward', r.avg_reward == null ? '—' : r.avg_reward.toFixed(1)]].map(([l, v]) => (
          <div key={l} className="rounded-lg bg-white/[.04] border border-blue/20 px-2 py-1"><div className="text-[10.5px] text-slate-400">{l}</div><div className="font-display font-bold text-[13px]">{v}</div></div>
        ))}
      </div>
      <div className="text-slate-300"><span className="text-slate-400">Last decision: </span>{a.last_decision ? a.last_decision.reason : 'no finished episode since adaptive mode was enabled'}</div>
      {!compact && <div className="text-[11px] text-slate-500">Raise when success ≥ {pct(a.thresholds.up_success)} and completion ≥ {pct(a.thresholds.up_completion)}; lower when success ≤ {pct(a.thresholds.down_success)} or completion ≤ {pct(a.thresholds.down_completion)}. Applies: {a.applies}.
        {a.transitions.length > 0 && <> Transitions: {a.transitions.map(t => `${t.from}→${t.to}`).join(', ')}.</>}</div>}
    </div>
  )
}

/* ================================================================ online-learning lineage */
export function OnlineLineage({ p }: { p: LoadedPolicy | null | undefined }) {
  const { config, session } = useSim()
  if (!config?.online_learning) return null
  const lin = session?.online_lineage
  if (!p?.online_child) {
    return <div className="text-[12px] text-slate-400">Online learning is on. The isolated child is created from the frozen checkpoint when the next episode starts{lin ? ` (lineage ${lin.child_id})` : ''}.</div>
  }
  return (
    <div className="text-[12px] text-slate-300 flex flex-col gap-0.5">
      <div><span className="text-slate-400">Parent checkpoint </span><b>{p.checkpoint_id ?? '—'}</b><span className="text-slate-500"> (frozen, files never modified)</span></div>
      <div><span className="text-slate-400">Child id </span><code className="text-[11.5px]">{p.online_child_id ?? lin?.child_id ?? '—'}</code></div>
      <div><span className="text-slate-400">Updates </span><b>{(p.child_updates ?? session?.online_updates ?? 0).toLocaleString()}</b>
        {lin && <span className="text-slate-500"> · {lin.episodes} episode{lin.episodes === 1 ? '' : 's'}{lin.last_saved_at_utc ? ` · saved ${lin.last_saved_at_utc.slice(11, 19)} UTC` : ''}</span>}</div>
      <div className="text-slate-400">{onlineChildText(p)}</div>
    </div>
  )
}

/* ================================================================ full simulation-config panel (Settings page) */
export function SimConfigPanel() {
  const { config, agents, session, refreshAgents } = useSim()
  // The registry can change (promotions, new variants): re-read it whenever this panel is opened.
  useEffect(() => { refreshAgents() }, [refreshAgents])
  const { run, err, busy } = useConfigure()
  const n = config?.num_robots ?? 2
  const current = agents.find(a => a.id === config?.agent)
  const cv = variantOf(current, n)
  const onlineOk = !!cv?.available && !!cv?.online_learning_supported
  const adaptiveOk = !!cv?.available && cv?.adaptive_difficulty_supported !== false
  return (
    <div className="flex flex-col gap-3">
      {err && <Notice tone="error">{err}</Notice>}
      {session?.config_notice && <Notice tone="info">{session.config_notice}</Notice>}
      <div>
        <div className="text-[13px] text-slate-300 mb-1.5">Robots</div>
        <RobotCount agent={current} value={n} busy={busy} onPick={k => run({ num_robots: k })} />
      </div>
      <div>
        <div className="text-[13px] text-slate-300 mb-1.5 flex items-center">Policy <span className="ml-auto text-[11px] text-slate-500">availability shown for {ROBOT_COUNT_LABEL[n]} · source GET /agents</span></div>
        {agents.length === 0 ? <Notice tone="warn">The backend policy registry has not been loaded (GET /agents failed or returned nothing).</Notice> : (
          <div className="flex flex-col gap-1.5">
            {agents.map(a => <PolicyRowButton key={a.id} a={a} n={n} current={a.id === config?.agent} busy={busy}
              onPick={(agent, robots) => run(robots === n ? { agent } : { agent, num_robots: robots })} />)}
          </div>
        )}
      </div>
      <div className="border-t border-blue/20 pt-2.5 flex flex-col gap-2">
        <label className={`flex items-center gap-3 text-[14px] ${onlineOk || config?.online_learning ? '' : 'opacity-50'}`} title={onlineOk ? undefined : cv?.reason ?? 'This variant does not support online learning.'}>
          <input type="checkbox" className="w-4 h-4 accent-cyan-400" checked={!!config?.online_learning} disabled={busy || (!onlineOk && !config?.online_learning)}
            onChange={e => run({ online_learning: e.target.checked })} />Online learning
          <span className="text-[11.5px] text-slate-500">{onlineOk ? `child of ${cv?.checkpoint_id ?? '—'} · frozen parent untouched` : `unavailable: ${cv?.reason ?? 'variant does not support online learning'}`}</span>
        </label>
        <OnlineLineage p={session?.loaded_policy} />
        <label className={`flex items-center gap-3 text-[14px] ${adaptiveOk || config?.adaptive_difficulty ? '' : 'opacity-50'}`}>
          <input type="checkbox" className="w-4 h-4 accent-cyan-400" checked={!!config?.adaptive_difficulty} disabled={busy || (!adaptiveOk && !config?.adaptive_difficulty)}
            onChange={e => run({ adaptive_difficulty: e.target.checked })} />Adaptive difficulty
        </label>
        <AdaptiveStatus a={session?.adaptive} />
      </div>
      <p className="text-[11.5px] text-slate-500">Pause before changing policy, robot count or online mode (the backend rejects it while running). Difficulty changes apply from the next episode. The policy and robot count are never switched automatically.</p>
    </div>
  )
}

/* ================================================================ compact config (2D/3D sidebars) */
export function SimConfigCompact() {
  const { config, agents, session, refreshAgents } = useSim()
  useEffect(() => { refreshAgents() }, [refreshAgents])
  const { run, err, busy } = useConfigure()
  const n = config?.num_robots ?? 2
  const current = agents.find(a => a.id === config?.agent)
  const cv = variantOf(current, n)
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-[12px] text-slate-400 block">Policy ({n === 1 ? 'solo' : 'paired'})
        <select className="neon w-full mt-1" value={config?.agent ?? ''} disabled={busy} onChange={e => run({ agent: e.target.value })}>
          {!config?.agent && <option value="">—</option>}
          {agents.map(a => {
            const v = variantOf(a, n)
            return <option key={a.id} value={a.id} disabled={!v?.available} title={v?.reason ?? undefined}>
              {a.label}{v?.available ? ` · ${v.encoder ?? '—'} · ${EVAL_LABEL[v.evaluation_status] ?? v.evaluation_status}` : ' · unavailable'}
            </option>
          })}
        </select>
      </label>
      {cv && !cv.available && <div className="text-[11px] text-danger">{cv.reason}</div>}
      <RobotCount agent={current} value={n} busy={busy} onPick={k => run({ num_robots: k })} />
      <div className="flex gap-3 text-[12px] mt-0.5">
        <label className="flex items-center gap-1.5" title={cv?.online_learning_supported ? undefined : cv?.reason ?? 'unsupported'}>
          <input type="checkbox" className="accent-cyan-400" checked={!!config?.online_learning} disabled={busy || (!cv?.online_learning_supported && !config?.online_learning)}
            onChange={e => run({ online_learning: e.target.checked })} />Online</label>
        <label className="flex items-center gap-1.5">
          <input type="checkbox" className="accent-cyan-400" checked={!!config?.adaptive_difficulty} disabled={busy}
            onChange={e => run({ adaptive_difficulty: e.target.checked })} />Adaptive</label>
      </div>
      {err && <div className="text-[11px] text-danger leading-snug">{err}</div>}
      {session?.config_notice && <div className="text-[11px] text-cyan leading-snug">{session.config_notice}</div>}
      <Link to="/settings" className="text-[11px] text-slate-500 hover:text-cyan">All policies, reasons & adaptive details →</Link>
    </div>
  )
}

/* ================================================================ live telemetry */
export function TelemetryView({ t, compact = false }: { t: Telemetry | null | undefined; compact?: boolean }) {
  if (!t || (!t.hrl && !t.ensemble)) return <div className="text-[11.5px] text-slate-500">No option/vote telemetry in the latest tick (only HRL and ensemble policies report it).</div>
  return (
    <div className="flex flex-col gap-1.5">
      {t.hrl && Object.entries(t.hrl).map(([rid, h]) => {
        const look = ROBOT_COLORS[rid] ?? ROBOT_COLORS.robot_1
        return (
          <div key={rid} className="rounded-lg bg-white/[.04] border border-blue/20 px-2 py-1.5 text-[11.5px]">
            <div className="flex items-center gap-1.5"><b style={{ color: look.main }}>{look.short}</b><span className="text-slate-400">option</span>
              <b className="font-display text-white">{h.option}</b><span className="text-slate-400">step {h.option_step}</span></div>
            <div className="text-slate-400 mt-0.5">last termination <span className="text-slate-200">{h.last_termination ?? '—'}</span>{!compact && <> · manager state {h.manager_state}</>}</div>
            <div className="text-slate-400">options {h.options_started} · manager upd {h.manager_updates} · worker upd {h.worker_updates}</div>
          </div>
        )
      })}
      {t.ensemble && Object.entries(t.ensemble).map(([rid, e]) => {
        const look = ROBOT_COLORS[rid] ?? ROBOT_COLORS.robot_1
        const MEMBERS = ['Q', 'SARSA', 'E-SARSA']
        return (
          <div key={rid} className="rounded-lg bg-white/[.04] border border-blue/20 px-2 py-1.5 text-[11.5px]">
            <div className="flex items-center gap-1.5"><b style={{ color: look.main }}>{look.short}</b><span className="text-slate-400">{e.strategy ?? 'ensemble'}</span>
              <span className="ml-auto">→ <b className="font-display text-white">{e.action}</b></span></div>
            <div className="flex flex-wrap gap-1 mt-1">
              {e.member_actions.map((m, i) => (
                <span key={i} className={`px-1.5 rounded border text-[10.5px] ${m === e.action ? 'border-emerald/60 text-emerald' : 'border-slate-600/60 text-slate-300'}`}>
                  {e.member_actions.length === 3 ? MEMBERS[i] : `m${i + 1}`}: {m ?? 'unseen'}
                </span>))}
            </div>
            {e.unseen_state && <div className="text-amber text-[10.5px] mt-0.5">state not in any member Q-table</div>}
          </div>
        )
      })}
    </div>
  )
}

/* ================================================================ HUD: what is running right now (used by 2D and 3D) */
export function PolicyHud({ compact = false }: { compact?: boolean }) {
  const { session, config, snapshot, telemetry, telemetryEpisode, episode, agents } = useSim()
  const p = session?.loaded_policy
  const child = !!p && (p.runtime_weights === 'online_child' || p.online_child)
  const color = ALGO_COLORS[p?.agent ?? config?.agent ?? ''] ?? '#7fb4ff'
  const label = p?.label ?? agents.find(a => a.id === config?.agent)?.label ?? config?.agent ?? '—'
  const robots = p?.num_robots ?? config?.num_robots
  const t = telemetryEpisode === episode ? telemetry : null
  return (
    <div className="flex flex-col gap-1.5 text-[12px]">
      <div className="flex items-center gap-1.5 flex-wrap">
        <b className="font-display text-[13.5px] truncate" style={{ color }}>{label}</b>
        {robots != null && <span className="text-[10.5px] font-display font-bold px-1.5 rounded border border-blue/40 text-slate-200">{robots === 1 ? 'SOLO' : 'PAIRED'}</span>}
        {p?.certified_baseline && !child && <span className="text-[10.5px] font-display font-bold px-1.5 rounded border border-emerald/50 text-emerald">CERTIFIED</span>}
      </div>
      {p ? (
        child
          ? <div className="text-amber leading-snug">{onlineChildText(p)}</div>
          : <div className="text-slate-300">frozen checkpoint <b>{p.checkpoint_id ?? '—'}</b> · {p.encoder}</div>
      ) : <div className="text-slate-500">No episode started yet: the backend loads the policy at episode start.</div>}
      {p && config && (p.agent !== config.agent || p.num_robots !== config.num_robots) &&
        <div className="text-[11px] text-cyan">Configured next: {agents.find(a => a.id === config.agent)?.label ?? config.agent} · {config.num_robots === 1 ? 'solo' : 'paired'} (applies at the next episode)</div>}
      <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-slate-400">
        <span>online <b className={config?.online_learning ? 'text-cyan' : 'text-slate-300'}>{config?.online_learning ? 'on' : 'off'}</b></span>
        <span>adaptive <b className={config?.adaptive_difficulty ? 'text-emerald' : 'text-slate-300'}>{config?.adaptive_difficulty ? 'on' : 'off'}</b></span>
        <span>active difficulty <b className="text-white capitalize">{snapshot?.difficulty ?? '—'}</b></span>
        {config && snapshot && config.difficulty !== snapshot.difficulty && <span>next <b className="text-amber capitalize">{config.difficulty}</b></span>}
      </div>
      {session?.adaptive?.pending_next && <div className="text-amber text-[11.5px]">Difficulty adjustment detected. It will take effect in the next episode.</div>}
      {session?.adaptive?.last_decision && !compact && <div className="text-[11px] text-slate-500">Adaptive: {session.adaptive.last_decision.reason}</div>}
      {session?.config_notice && <div className="text-[11px] text-cyan">{session.config_notice}</div>}
      {(t?.hrl || t?.ensemble || !compact) && <TelemetryView t={t} compact={compact} />}
    </div>
  )
}
