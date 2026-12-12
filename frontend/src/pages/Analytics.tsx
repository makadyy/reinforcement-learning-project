import { useEffect, useMemo, useState } from 'react'
import { ChartNoAxesCombined } from 'lucide-react'
import { fmt, pct, ROBOT_COLORS, useSim } from '../stores/sim'
import { AlgoBars, ALGO_COLORS, ALGO_LABELS, TrendChart } from '../components/charts'
import { EVENT_COLOR, EventList } from '../components/hud'
import { Empty, Item, Panel, Stagger, Tabs } from '../components/ui'
import type { GuidedArtifacts } from '../api/client'
import { EvidenceSection, GROUP_TITLE, type EvidenceGroup } from '../components/evidence'
import { policyIdentityText } from '../api/client'

const LEVELS = ['easy', 'medium', 'hard'] as const
const GUIDED = 'expected_sarsa_guided'

/** Active se-2.1-guided checkpoint metrics, read only from the manifest-linked evaluation report. */
function GuidedMetrics({ g, robots }: { g: GuidedArtifacts | undefined; robots?: boolean }) {
  const ev = g?.evaluation
  const meta = g?.checkpoint.meta
  const kind = g?.manifest?.evaluation_kind === 'final_holdout' ? 'final held-out' : 'development'
  const cols: [string, 'team' | 'robot_1' | 'robot_2'][] = robots ? [['Robot 1', 'robot_1'], ['Robot 2', 'robot_2']] : [['Team', 'team'], ['Robot 1', 'robot_1'], ['Robot 2', 'robot_2']]
  return (
    <Panel title={<span><span style={{ color: ALGO_COLORS[GUIDED] }}>Certified baseline · {ALGO_LABELS[GUIDED]} · paired</span>{meta ? ` · ${meta.checkpoint_id}` : ''}</span>}
      right={<span className="text-[11.5px] text-slate-400">{ev ? `${kind} evaluation · ${ev.episodes_per_level} seeds/level from ${ev.seed_start} · greedy · encoder ${meta?.encoder ?? '—'}` : ''}</span>}>
      {!ev ? <Empty>{g?.checkpoint.reason ?? g?.errors.join(' · ') ?? 'No guided evaluation report.'}</Empty> : (
        <table className="w-full text-[13px]">
          <thead className="text-slate-400 text-left"><tr><th className="py-1 font-normal">Level</th>{cols.map(([l]) => <th key={l} className="font-normal">{l} (count · 95% CI)</th>)}{!robots && <th className="font-normal">Advisor agreement</th>}{robots && <th className="font-normal">Fairness gap</th>}</tr></thead>
          <tbody>{LEVELS.map(l => { const v = ev.levels[l]; if (!v) return null; return (
            <tr key={l} className="border-t border-blue/15"><td className="py-1.5 capitalize">{l}</td>
              {cols.map(([, k]) => { const c = v[`${k}_ci95` as const]; return (
                <td key={k}><div className="flex items-center gap-2"><div className="w-24 h-2.5 rounded-full bg-white/5 overflow-hidden"><div className="h-full rounded-full" style={{ width: `${100 * v[k]}%`, background: ALGO_COLORS[GUIDED] }} /></div>
                  <b>{v[`${k}_count` as const]}/{v.n}</b><span className="text-slate-500 text-[11px]">{c ? `${(100 * c[0]).toFixed(1)}–${(100 * c[1]).toFixed(1)}%` : ''}</span></div></td>) })}
              {!robots && <td>{v.advice_agreement != null ? pct(v.advice_agreement) : '—'}</td>}
              {robots && <td>{v.fairness_gap_pp != null ? `${v.fairness_gap_pp} pp` : '—'}</td>}
            </tr>) })}</tbody>
        </table>)}
      <div className="text-[11px] text-slate-500 mt-2">Separate from the legacy se-1.3 charts below: different encoder, checkpoint and seed suite, so the numbers are not comparable bar-for-bar.</div>
    </Panel>)
}

type Tab = 'performance' | 'policies' | 'robots' | 'events'
const ALGOS = ['q_learning', 'sarsa', 'expected_sarsa']

/** Analytics (05_training_analytics.png). Training curves, fixed-seed evaluation and the live session are kept separate. */
export default function AnalyticsPage() {
  const { results, snapshot, session, events, policies, policiesError, refreshPolicies } = useSim()
  useEffect(() => { refreshPolicies() }, [refreshPolicies])
  const guided = results?.guided_rl
  const [tab, setTab] = useState<Tab>('performance')
  const [algo, setAlgo] = useState('expected_sarsa')
  const [diff, setDiff] = useState('easy')
  const curves = results?.training_curves?.curves as Record<string, any[]> | undefined
  const ev = results?.evaluation?.evaluation as Record<string, Record<string, any>> | undefined
  const series = useMemo(() => (curves?.[algo] ?? []).filter((_, i, arr) => i % Math.max(1, Math.ceil(arr.length / 24)) === 0 || i === arr.length - 1).map(p => ({ episode: p.episode, success: +(100 * p.success_rate).toFixed(1), reward: +p.avg_reward.toFixed(1) })), [curves, algo])
  const last = series[series.length - 1]
  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    events.forEach(e => { c[e.type] = (c[e.type] ?? 0) + 1 })
    return Object.entries(c).sort((a, b) => b[1] - a[1])
  }, [events])

  return (
    <Stagger className="frame min-h-full min-w-[1100px] p-4 flex flex-col gap-4">
      <Item className="flex items-center gap-4">
        <h1 className="font-display font-bold text-[24px] flex items-center gap-2.5"><ChartNoAxesCombined className="text-cyan" /> Analytics</h1>
        <Tabs id="analytics" value={tab} onChange={setTab} tabs={[{ id: 'performance', label: 'Performance' }, { id: 'policies', label: 'Policy evaluations' }, { id: 'robots', label: 'Robots' }, { id: 'events', label: 'Events' }]} />
        {tab === 'performance' && (
          <div className="ml-auto flex gap-1.5">
            <span className="text-[12px] text-slate-500 self-center mr-1">legacy se-1.3:</span>
            {ALGOS.map(a => <button key={a} onClick={() => setAlgo(a)} className={`btn-neon !py-1.5 !text-[13px] ${algo === a ? 'active' : ''}`} style={algo === a ? { borderColor: ALGO_COLORS[a] } : undefined}>{ALGO_LABELS[a]}</button>)}
          </div>
        )}
      </Item>

      {tab === 'performance' && (<>
        <Item><GuidedMetrics g={guided} /></Item>
        <Item className="text-[12px] font-display font-bold uppercase tracking-wider text-slate-400 -mb-2">Legacy se-1.3 runs (historical, not the active policy)</Item>
        <Item className="grid grid-cols-2 gap-4">
          <Panel title="Legacy · Success Rate Trend" right={<span className="text-[11.5px] text-slate-400">training · {ALGO_LABELS[algo]} · 250-ep windows</span>}>
            {series.length ? <TrendChart data={series} x="episode" y="success" unit="%" domain={[0, 100]} height={290} badge={last ? `${last.success.toFixed(1)}%` : null} xFmt={v => `${v / 1000}k`} />
              : <Empty>No training curve. Run <code>python -m app.training.train</code>.</Empty>}
          </Panel>
          <Panel title="Legacy · Reward Trend" right={<span className="text-[11.5px] text-slate-400">avg team reward / episode</span>}>
            {series.length ? <TrendChart data={series} x="episode" y="reward" height={290} badge={last ? `${last.reward >= 0 ? '+' : ''}${last.reward.toFixed(1)}` : null} xFmt={v => `${v / 1000}k`} />
              : <Empty>No training curve.</Empty>}
          </Panel>
        </Item>
        <Item className="flex items-center gap-2">
          <span className="text-[13px] text-slate-400">Legacy evaluation difficulty</span>
          {['easy', 'medium', 'hard'].map(d => <button key={d} onClick={() => setDiff(d)} className={`btn-neon !py-1 capitalize ${diff === d ? 'active' : ''}`}>{d}</button>)}
          <span className="text-[12px] text-slate-500 ml-2">{results?.evaluation?.suite ?? '—'} · greedy policy · raw rewards (no shaping)</span>
        </Item>
        <Item className="grid grid-cols-2 gap-4">
          <Panel title="Legacy · Team success (both robots finish)">
            {ev ? <AlgoBars data={Object.entries(ev).map(([k, v]) => ({ key: k, name: ALGO_LABELS[k].replace('Ensemble ', 'Ens. '), value: +(100 * v[diff].success_rate).toFixed(1) }))} /> : <Empty>No evaluation results.</Empty>}
          </Panel>
          <Panel title="Legacy · Average team reward">
            {ev ? <AlgoBars unit="" data={Object.entries(ev).map(([k, v]) => ({ key: k, name: ALGO_LABELS[k].replace('Ensemble ', 'Ens. '), value: +v[diff].avg_reward.toFixed(1) }))} /> : <Empty>No evaluation results.</Empty>}
          </Panel>
        </Item>
      </>)}

      {tab === 'policies' && (<>
        <Item className="text-[12.5px] text-slate-400">Source: <code>GET /api/v1/policies</code>. Solo and paired variants are separate experiments and are never mixed in one chart; counts appear only for reports whose checkpoint identity is SHA-256-bound to the variant's files.
          {policiesError && <span className="text-danger"> Could not load policies: {policiesError}</span>}</Item>
        {(['certified', 'compact', 'ensemble', 'hrl'] as EvidenceGroup[]).map(g => (
          <Item key={g} className="flex flex-col gap-2">
            <div className="text-[12px] font-display font-bold uppercase tracking-wider text-slate-300">{GROUP_TITLE[g]}</div>
            {g === 'certified' && <GuidedMetrics g={guided} />}
            <EvidenceSection group={g} policies={policies} />
          </Item>
        ))}
        <Item className="text-[12px] text-slate-500">Legacy se-1.3 results are on the Performance tab, labelled legacy; they use a different encoder and seed suite.</Item>
      </>)}

      {tab === 'robots' && (
        <Item className="grid grid-cols-2 gap-4">
          <div className="col-span-2"><GuidedMetrics g={guided} robots /></div>
          {['robot_1', 'robot_2'].map(id => {
            const r = snapshot?.robots.find(x => x.id === id)
            const look = ROBOT_COLORS[id]
            return (
              <Panel key={id} title={<span style={{ color: look.main }}>{look.label} · current episode</span>}>
                {!r ? <Empty>Not in the current episode.</Empty> : (
                  <div className="grid grid-cols-3 gap-2.5">
                    {[['Battery', `${r.battery_pct}%`], ['Reward', fmt(r.total_reward)], ['Deliveries', String(r.deliveries)], ['Status', r.status], ['Carrying', r.carrying ? 'yes' : 'no'], ['Last action', r.last_action ?? '—']].map(([l, v]) => (
                      <div key={l} className="rounded-xl bg-white/[.04] border border-blue/20 p-3"><div className="text-[12px] text-slate-400">{l}</div><div className="font-display font-bold text-[20px] capitalize">{v}</div></div>
                    ))}
                  </div>
                )}
              </Panel>
            )
          })}
          <Panel title="Legacy se-1.3 · Per-robot success in evaluation" className="col-span-2" right={<span className="text-[11.5px] text-slate-400">share of robots that finished all packages · {diff}</span>}>
            {ev ? <AlgoBars data={Object.entries(ev).map(([k, v]) => ({ key: k, name: ALGO_LABELS[k], value: +(100 * v[diff].robot_success_rate).toFixed(1) }))} /> : <Empty>No evaluation results.</Empty>}
          </Panel>
          <Panel title="Live session" className="col-span-2" right={<span className="text-[11.5px] text-slate-400">policy in use: {policyIdentityText(session?.loaded_policy)}</span>}>
            <div className="grid grid-cols-5 gap-2.5">
              {[['Episodes', String(session?.episodes ?? 0)], ['Team success', pct(session?.success_rate)], ['Robot success', pct(session?.robot_success_rate)], ['Avg reward', fmt(session?.avg_reward)], ['Deliveries', String(session?.deliveries ?? 0)]].map(([l, v]) => (
                <div key={l} className="rounded-xl bg-white/[.04] border border-blue/20 p-3"><div className="text-[12px] text-slate-400">{l}</div><div className="font-display font-bold text-[20px]">{v}</div></div>
              ))}
            </div>
          </Panel>
        </Item>
      )}

      {tab === 'events' && (
        <Item className="grid gap-4" style={{ gridTemplateColumns: '1fr 1.3fr' }}>
          <Panel title="Event counts (live buffer, last 60)">
            {counts.length ? (
              <div className="flex flex-col gap-2">
                {counts.map(([t, n]) => (
                  <div key={t} className="flex items-center gap-3 text-[13px]">
                    <span className="w-40 truncate text-slate-300">{t.replace(/_/g, ' ')}</span>
                    <div className="flex-1 h-3 rounded-full bg-white/5 overflow-hidden"><div className="h-full rounded-full" style={{ width: `${(100 * n) / counts[0][1]}%`, background: EVENT_COLOR[t] ?? '#7b8bb5', boxShadow: `0 0 8px ${EVENT_COLOR[t] ?? '#7b8bb5'}` }} /></div>
                    <b className="w-8 text-right">{n}</b>
                  </div>
                ))}
              </div>
            ) : <Empty>No events yet.</Empty>}
          </Panel>
          <Panel title="Event stream"><div className="max-h-[560px] overflow-auto scroll-thin pr-1"><EventList events={events} limit={60} /></div></Panel>
        </Item>
      )}
    </Stagger>
  )
}
