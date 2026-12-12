/* Evaluation evidence from GET /policies. Numbers are shown only when the backend
   says the report is bound to the variant's exact files (binding status sha256_verified). */
import type { ReactNode } from 'react'
import type { PolicyEvalLevel, PolicyEvalReport, PolicyRow, PolicyVariant, ReportBinding } from '../api/client'
import { ALGO_COLORS } from './charts'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Chip, Empty, Panel } from './ui'
import { EVAL_LABEL, FAMILY_LABEL, ROBOT_COUNT_LABEL } from './policy'

export const LEVELS = ['easy', 'medium', 'hard'] as const
export const LEVEL_COLORS: Record<string, string> = { easy: '#28e8a1', medium: '#ffb648', hard: '#ff4d70' }
export type ReportKey = 'final' | 'promotion_gate' | 'development'
export const REPORT_LABEL: Record<ReportKey, string> = { final: 'final held-out', promotion_gate: 'promotion gate', development: 'development' }

export const ciText = (c?: [number, number] | null) => (c ? `${(100 * c[0]).toFixed(1)}–${(100 * c[1]).toFixed(1)}%` : '')

/** The strongest report that is SHA-256-bound to the variant (final > promotion_gate > development). */
export function boundReport(v: PolicyVariant | null | undefined): { key: ReportKey; report: PolicyEvalReport; binding: ReportBinding } | null {
  const ev = v?.evaluation
  if (!ev) return null
  for (const key of ['final', 'promotion_gate', 'development'] as ReportKey[]) {
    const rep = ev[key]
    const b = ev[`${key}_binding` as const]
    if (rep && b?.status === 'sha256_verified') return { key, report: rep, binding: b }
  }
  return null
}

/** Reports that exist but are NOT sha256_verified (status + note, never their numbers). */
export function unboundReports(v: PolicyVariant | null | undefined): { key: ReportKey; binding: ReportBinding }[] {
  const ev = v?.evaluation
  if (!ev) return []
  return (['final', 'promotion_gate', 'development'] as ReportKey[])
    .map(key => ({ key, binding: ev[`${key}_binding` as const] as ReportBinding | null | undefined, rep: ev[key] }))
    .filter(x => x.binding && x.binding.status !== 'sha256_verified')
    .map(x => ({ key: x.key, binding: x.binding! }))
}

export function BindingChip({ b }: { b: ReportBinding | null | undefined }) {
  if (!b) return null
  const tone = b.status === 'sha256_verified' ? 'green' : b.status === 'rejected' ? 'red' : 'amber'
  const text = b.status === 'sha256_verified' ? 'SHA-256 bound' : b.status === 'rejected' ? 'report rejected' : 'pre-binding report'
  return <span title={b.note}><Chip tone={tone} className="!py-0 !px-1.5 !text-[10.5px]">{text}</Chip></span>
}

export function CountCell({ k, n, c }: { k: number | undefined; n: number; c?: [number, number] | null }) {
  if (k == null) return <span className="text-slate-500">—</span>
  return <span><b>{k}/{n}</b>{c && <span className="text-slate-500 text-[10.5px] ml-1">CI {ciText(c)}</span>}</span>
}

/** Per-level team (and per-robot) counts with Wilson 95% CIs. */
export function LevelTable({ report, robots, extra = false }: { report: PolicyEvalReport; robots: number; extra?: boolean }) {
  const cols: [string, (l: PolicyEvalLevel) => ReactNode][] = [
    ['Team', l => <CountCell k={l.team_count} n={l.n} c={l.team_ci95} />],
    ['Robot 1', l => <CountCell k={l.robot_1_count} n={l.n} c={l.robot_1_ci95} />],
  ]
  if (robots === 2) cols.push(['Robot 2', l => <CountCell k={l.robot_2_count} n={l.n} c={l.robot_2_ci95} />])
  if (extra) {
    cols.push(['Avg return', l => (l.avg_return == null ? '—' : l.avg_return.toFixed(1))])
    cols.push(['Deliv./100 steps', l => (l.throughput_deliveries_per_100_steps == null ? '—' : l.throughput_deliveries_per_100_steps.toFixed(2))])
    cols.push(['Collisions', l => l.collisions ?? '—'])
    cols.push(['Deadlocks', l => l.deadlock_episodes ?? '—'])
    if (robots === 2) cols.push(['Fairness gap', l => (l.fairness_gap_pp == null ? '—' : `${l.fairness_gap_pp} pp`)])
  }
  return (
    <table className="w-full text-[12px]">
      <thead className="text-slate-400 text-left"><tr><th className="font-normal py-1">Level</th>{cols.map(([h]) => <th key={h} className="font-normal">{h}</th>)}</tr></thead>
      <tbody>{LEVELS.map(lv => {
        const l = report.levels[lv]
        if (!l) return null
        return <tr key={lv} className="border-t border-blue/10"><td className="py-1 capitalize" style={{ color: LEVEL_COLORS[lv] }}>{lv}</td>{cols.map(([h, f]) => <td key={h}>{f(l)}</td>)}</tr>
      })}</tbody>
    </table>
  )
}

/** Every policy x {solo, paired}: availability, identity, and SHA-bound evaluation counts. */
export function ModelInventory({ policies, error }: { policies: PolicyRow[]; error: string | null }) {
  if (error) return <Empty>Could not load GET /policies: {error}</Empty>
  if (!policies.length) return <Empty>GET /policies returned no policies yet.</Empty>
  return (
    <table className="w-full text-[12.5px]">
      <thead className="text-slate-400 text-left"><tr>
        <th className="font-normal py-1.5">Policy</th><th className="font-normal">Robots</th><th className="font-normal">Status</th><th className="font-normal">Checkpoint</th>
        <th className="font-normal">Encoder</th><th className="font-normal">Evaluation</th><th className="font-normal">Team successes per level (SHA-256-bound reports only)</th>
      </tr></thead>
      <tbody>{policies.flatMap(p => [1, 2].map(n => {
        const v = p.variants[String(n)]
        const b = boundReport(v)
        const unbound = unboundReports(v)
        return (
          <tr key={`${p.id}-${n}`} className="border-t border-blue/15 align-top">
            {n === 1 && <td rowSpan={2} className="py-1.5 pr-2">
              <div className="font-display font-bold" style={{ color: ALGO_COLORS[p.id] ?? '#7fb4ff' }}>{p.label}</div>
              <div className="text-[11px] text-slate-500">{FAMILY_LABEL[p.family] ?? p.family}</div>
            </td>}
            <td className="py-1.5 text-slate-300 whitespace-nowrap">{ROBOT_COUNT_LABEL[n]}</td>
            <td>{v?.available ? <span className="text-emerald">available</span> : <span className="text-slate-500" title={v?.reason ?? undefined}>unavailable<div className="text-[10.5px] text-slate-500 max-w-[260px] leading-snug">{v?.reason ?? 'not reported'}</div></span>}</td>
            <td>{v?.checkpoint_id ?? '—'}{v?.certified_baseline && <div><Chip tone="green" className="!py-0 !px-1.5 !text-[10.5px]">certified baseline</Chip></div>}</td>
            <td className="text-slate-300">{v?.encoder ?? '—'}</td>
            <td>{v?.available ? <span>{EVAL_LABEL[v.evaluation_status] ?? v.evaluation_status}</span> : '—'}
              {v?.evaluation?.evaluation_kind && <div className="text-[10.5px] text-slate-500">kind: {v.evaluation.evaluation_kind}</div>}</td>
            <td>
              {b ? (
                <div>
                  <div className="text-[11px] text-slate-400 mb-0.5">{REPORT_LABEL[b.key]} · seeds {b.report.seed_start}+{b.report.episodes_per_level}/level <BindingChip b={b.binding} /></div>
                  <div className="flex gap-3 flex-wrap">{LEVELS.map(lv => {
                    const l = b.report.levels[lv]
                    return l ? <span key={lv}><span className="capitalize" style={{ color: LEVEL_COLORS[lv] }}>{lv}</span> <CountCell k={l.team_count} n={l.n} c={l.team_ci95} /></span> : null
                  })}</div>
                </div>
              ) : <span className="text-slate-500 text-[11.5px]">{v?.available ? 'no SHA-256-bound report' : '—'}</span>}
              {unbound.map(u => <div key={u.key} className="text-[10.5px] text-slate-500 mt-0.5">{REPORT_LABEL[u.key]}: <BindingChip b={u.binding} /> {u.binding.note}</div>)}
            </td>
          </tr>
        )
      }))}</tbody>
    </table>
  )
}

/* ================================================================ grouped evidence (Analytics / Report) */
export type EvidenceGroup = 'certified' | 'compact' | 'ensemble' | 'hrl'
export const GROUP_TITLE: Record<EvidenceGroup, string> = {
  certified: 'Certified guided baseline (ft51b)', compact: 'Other compact policies', ensemble: 'Ensembles', hrl: 'Hierarchical RL (Options/SMDP)',
}
export function groupOf(p: PolicyRow, v: PolicyVariant | undefined): EvidenceGroup {
  if (v?.certified_baseline) return 'certified'
  if (p.family === 'ensemble') return 'ensemble'
  if (p.family === 'hrl') return 'hrl'
  return 'compact'
}

/** Team success per level for ONE group and ONE robot count; the chart title always states solo/paired. */
function GroupChart({ rows, n }: { rows: { p: PolicyRow; b: NonNullable<ReturnType<typeof boundReport>> }[]; n: number }) {
  const data = LEVELS.map(lv => {
    const row: Record<string, any> = { level: lv }
    rows.forEach(({ p, b }) => { const l = b.report.levels[lv]; row[p.id] = l ? +(100 * l.team).toFixed(1) : null })
    return row
  })
  return (
    <ResponsiveContainer width="100%" height={170}>
      <BarChart data={data} margin={{ top: 6, right: 8, left: -14, bottom: 0 }}>
        <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
        <XAxis dataKey="level" stroke="#8a9bc4" fontSize={11} tickLine={false} />
        <YAxis stroke="#8a9bc4" fontSize={11} tickLine={false} unit="%" domain={[0, 100]} />
        <Tooltip contentStyle={{ background: '#0a1430', border: '1px solid rgba(64,130,255,.5)', borderRadius: 10, fontSize: 12 }} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {rows.map(({ p, b }) => <Bar key={p.id} dataKey={p.id} isAnimationActive={false} radius={[5, 5, 0, 0]} fill={ALGO_COLORS[p.id] ?? '#3478ff'}
          name={`${p.label} · ${n === 1 ? 'solo' : 'paired'} · ${REPORT_LABEL[b.key]} n=${b.report.episodes_per_level}`} />)}
      </BarChart>
    </ResponsiveContainer>
  )
}

export function EvidenceSection({ group, policies, extra = true }: { group: EvidenceGroup; policies: PolicyRow[]; extra?: boolean }) {
  return (
    <div className="grid grid-cols-2 gap-4">
      {[1, 2].map(n => {
        const items = policies.map(p => ({ p, v: p.variants[String(n)] })).filter(({ p, v }) => groupOf(p, v) === group)
        const bound = items.map(({ p, v }) => ({ p, v, b: boundReport(v) }))
        const withNumbers = bound.filter(x => x.b) as { p: PolicyRow; v: PolicyVariant; b: NonNullable<ReturnType<typeof boundReport>> }[]
        return (
          <Panel key={n} title={`${GROUP_TITLE[group]} · ${n === 1 ? 'SOLO (1 robot)' : 'PAIRED (2 robots)'}`}>
            {!items.length ? <Empty>No {n === 1 ? 'solo' : 'paired'} variant in this group.</Empty> : (
              <div className="flex flex-col gap-2.5">
                {withNumbers.length > 1 && <GroupChart rows={withNumbers} n={n} />}
                {bound.map(({ p, v, b }) => (
                  <div key={p.id} className="rounded-lg border border-blue/20 bg-white/[.02] p-2">
                    <div className="flex items-center gap-2 flex-wrap text-[12.5px]">
                      <b className="font-display" style={{ color: ALGO_COLORS[p.id] ?? '#7fb4ff' }}>{p.label}</b>
                      <span className="text-slate-400">{v?.checkpoint_id ?? '—'} · {v?.encoder ?? '—'}</span>
                      {b && <span className="text-[11px] text-slate-400 ml-auto">{REPORT_LABEL[b.key]} · seeds {b.report.seed_start}+{b.report.episodes_per_level}/level <BindingChip b={b.binding} /></span>}
                    </div>
                    {!v?.available ? <div className="text-[11.5px] text-slate-500 mt-1">Unavailable: {v?.reason ?? 'not reported by the API'}</div>
                      : b ? <div className="mt-1"><LevelTable report={b.report} robots={n} extra={extra} /></div>
                      : <div className="text-[11.5px] text-slate-500 mt-1">No SHA-256-bound evaluation report for this variant
                          {unboundReports(v).map(u => <span key={u.key}> · {REPORT_LABEL[u.key]}: {u.binding.note}</span>)}
                          {v.certified_baseline && <span> · its manifest-pinned ft51b numbers are shown in the certified-baseline panel</span>}.</div>}
                  </div>
                ))}
              </div>
            )}
          </Panel>
        )
      })}
    </div>
  )
}
