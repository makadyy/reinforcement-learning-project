import { useMemo, type ReactNode } from 'react'
import { BrainCircuit } from 'lucide-react'
import { pct, useSim } from '../stores/sim'
import { liveMatch, type GuidedArtifacts, type GuidedEvalLevel, type LoadedPolicy, type ReportBinding } from '../api/client'
import { ALGO_COLORS, ALGO_LABELS, MultiLine } from '../components/charts'
import { Chip, Empty, Item, Panel, Stagger } from '../components/ui'

const LEVELS = ['easy', 'medium', 'hard'] as const
const LEVEL_COLORS: Record<string, string> = { easy: '#28e8a1', medium: '#ffb648', hard: '#ff4d70' }
const LEVEL_LABELS: Record<string, string> = { easy: 'Easy', medium: 'Medium', hard: 'Hard' }
const WINDOW = 50

/** Rolling mean over each difficulty's own training episodes (source: training_history.json). */
function rollingByLevel(history: NonNullable<GuidedArtifacts['training_history']>, field: 'success' | 'agreement') {
  const buckets: Record<string, number[]> = { easy: [], medium: [], hard: [] }
  const rows: any[] = []
  history.forEach(h => {
    const b = buckets[h.difficulty]
    if (!b) return
    b.push(field === 'success' ? (h.success ? 1 : 0) : h.agreement)
    const row: any = { episode: h.episode }
    LEVELS.forEach(l => {
      const w = buckets[l].slice(-WINDOW)
      row[l] = w.length ? +(100 * w.reduce((s, v) => s + v, 0) / w.length).toFixed(1) : null
    })
    rows.push(row)
  })
  return rows
}

const ci = (c?: [number, number]) => (c ? `[${(100 * c[0]).toFixed(1)}, ${(100 * c[1]).toFixed(1)}]` : '')
function Count({ k, n, rate, c }: { k: number; n: number; rate: number; c?: [number, number] }) {
  return (
    <div>
      <div className="font-display font-bold">{k}/{n} <span className="text-slate-300">· {(100 * rate).toFixed(1)}%</span></div>
      {c && <div className="text-[11px] text-slate-500">95% CI {ci(c)}</div>}
    </div>
  )
}

function BindingChip({ b }: { b: ReportBinding | null | undefined }) {
  if (!b) return null
  const tone = b.status === 'sha256_verified' ? 'green' : b.status === 'rejected' ? 'red' : 'amber'
  const text = b.status === 'sha256_verified' ? 'report SHA-256 = model files' : b.status === 'rejected' ? 'report rejected' : 'pinned by manifest'
  return <span title={b.note}><Chip tone={tone}>{text}</Chip></span>
}

function GuidedSection({ g, loaded }: { g: GuidedArtifacts | undefined; loaded: LoadedPolicy | null | undefined }) {
  const hist = g?.training_history ?? null
  const succ = useMemo(() => (hist ? rollingByLevel(hist, 'success') : []), [hist])
  const agree = useMemo(() => (hist ? rollingByLevel(hist, 'agreement') : []), [hist])
  if (!g) return <Item><Panel title="Active RL policy"><Empty>Guided checkpoint data not reported by the API.</Empty></Panel></Item>
  const meta = g.checkpoint.meta
  const ev = g.evaluation
  const match = liveMatch(meta, loaded)
  const ver = g.verification
  const evalKind = g.manifest?.evaluation_kind === 'final_holdout' ? 'final held-out evaluation' : 'evaluation'
  const color = ALGO_COLORS.expected_sarsa_guided
  const rows: [string, ReactNode][] = meta ? [
    ['Policy', <span style={{ color }} className="font-semibold">{ALGO_LABELS.expected_sarsa_guided}</span>],
    ['Checkpoint', meta.checkpoint_id],
    ['Algorithm', 'Expected SARSA (tabular, one Q-table per robot)'],
    ['Encoder', meta.encoder],
    ['Training', `${meta.training_episodes.toLocaleString()} episodes · seed ${meta.training_seed}`],
    ['α / γ', `${meta.alpha} / ${meta.gamma}`],
    ['Q rows R1 / R2', `${meta.q_table_size_by_robot.robot_1?.toLocaleString()} / ${meta.q_table_size_by_robot.robot_2?.toLocaleString()}`],
    ['SHA-256 R1', <code className="text-[11px]">{meta.sha256_by_robot.robot_1?.slice(0, 16)}…</code>],
    ['SHA-256 R2', <code className="text-[11px]">{meta.sha256_by_robot.robot_2?.slice(0, 16)}…</code>],
  ] : []
  return (
    <>
      <Item className="grid gap-4" style={{ gridTemplateColumns: '1fr 2fr' }}>
        <Panel title="Active RL checkpoint" right={g.checkpoint.available
          ? <Chip tone="green">validated</Chip> : <Chip tone="red">unavailable</Chip>}>
          {meta ? (
            <table className="w-full text-[13px]"><tbody>
              {rows.map(([l, v]) => (
                <tr key={l} className="border-t border-blue/15"><td className="py-1.5 text-slate-400 pr-3">{l}</td><td>{v}</td></tr>))}
            </tbody></table>
          ) : <Empty>{g.checkpoint.reason ?? 'No active checkpoint.'}</Empty>}
          <div className="mt-2 text-[12px]">
            {match === true && <span className="text-emerald">Live simulation is running these exact Q-table files (SHA-256 match).</span>}
            {match === false && <span className="text-danger">Live simulation loaded different Q-table files than shown here.</span>}
            {match === null && <span className="text-slate-500">Live check: start a simulation with this policy to confirm the loaded files.</span>}
          </div>
          <p className="text-[11.5px] text-slate-500 mt-2">The route-advisor action is one input feature. The learned Q-tables choose every action; the advisor never overrides them.
            Requires 2 robots: this pair was trained and evaluated only as a cooperating team.</p>
        </Panel>
        <Panel title={ev ? `Results · ${evalKind} · ${ev.episodes_per_level} episodes per level` : 'Results'}
          right={ev && <span className="flex items-center gap-2 text-[11px] text-slate-400">seeds {ev.seed_start}–{ev.seed_start + ev.episodes_per_level - 1} · greedy, no learning <BindingChip b={g.evaluation_binding} /></span>}>
          {ev ? (
            <table className="w-full text-[13px]">
              <thead className="text-slate-400 text-left"><tr><th className="py-1.5">Level</th><th>Team</th><th>Robot 1</th><th>Robot 2</th><th>Advisor agreement</th></tr></thead>
              <tbody>{LEVELS.map(l => {
                const v: GuidedEvalLevel | undefined = ev.levels[l]
                if (!v) return null
                return (
                  <tr key={l} className="border-t border-blue/15 align-top">
                    <td className="py-2 font-semibold" style={{ color: LEVEL_COLORS[l] }}>{LEVEL_LABELS[l]}</td>
                    <td><Count k={v.team_count} n={v.n} rate={v.team} c={v.team_ci95} /></td>
                    <td><Count k={v.robot_1_count} n={v.n} rate={v.robot_1} c={v.robot_1_ci95} /></td>
                    <td><Count k={v.robot_2_count} n={v.n} rate={v.robot_2} c={v.robot_2_ci95} /></td>
                    <td>{v.advice_agreement != null ? pct(v.advice_agreement) : '—'}</td>
                  </tr>)
              })}</tbody>
            </table>
          ) : <Empty>{g.errors.join(' · ') || 'No evaluation report.'}</Empty>}
          {ver && (
            <div className="mt-2 text-[11.5px] text-slate-400 flex items-center gap-2 flex-wrap">
              <span>Re-run after runtime integration (same seeds):</span>
              {LEVELS.map(l => ver.levels[l] && <span key={l}><span style={{ color: LEVEL_COLORS[l] }}>{LEVEL_LABELS[l]}</span> {ver.levels[l].team_count}/{ver.levels[l].n}</span>)}
              <BindingChip b={g.verification_binding} />
            </div>)}
        </Panel>
      </Item>
      <Item className="grid grid-cols-2 gap-4">
        <Panel title={`Training success · rolling ${WINDOW} per level`} right={<span className="text-[11px] text-slate-400">source: training_history.json · exploration on</span>}>
          {succ.length ? <MultiLine data={succ} keys={[...LEVELS]} unit="%" colors={LEVEL_COLORS} labels={LEVEL_LABELS} xFmt={v => String(v)} domain={[0, 100]} />
            : <Empty>No training history.</Empty>}
        </Panel>
        <Panel title={`Policy ↔ advisor agreement · rolling ${WINDOW}`} right={<span className="text-[11px] text-slate-400">share of ticks where the Q-table chose the advised action</span>}>
          {agree.length ? <MultiLine data={agree} keys={[...LEVELS]} unit="%" colors={LEVEL_COLORS} labels={LEVEL_LABELS} xFmt={v => String(v)} domain={[0, 100]} />
            : <Empty>No training history.</Empty>}
        </Panel>
      </Item>
    </>
  )
}

export default function TrainingPage() {
  const { results, agents, session } = useSim()
  const curves = results?.training_curves?.curves as Record<string, any[]> | undefined
  const tc = results?.training_curves
  const ev = results?.evaluation?.evaluation as Record<string, Record<string, any>> | undefined
  const build = (metric: string, scale = 1) => {
    if (!curves) return []
    const names = Object.keys(curves)
    return curves[names[0]].map((p: any, i: number) => {
      const row: any = { episode: p.episode }
      names.forEach(n => { row[n] = +((curves[n][i]?.[metric] ?? 0) * scale).toFixed(2) })
      return row
    })
  }
  const succ = useMemo(() => build('success_rate', 100), [curves])
  const rew = useMemo(() => build('avg_reward'), [curves])
  const del = useMemo(() => build('avg_deliveries'), [curves])
  const keys = curves ? Object.keys(curves) : []
  const legacy = results?.legacy_encoder ?? 'se-1.3'
  return (
    <Stagger className="frame min-h-full min-w-[1100px] p-4 flex flex-col gap-4">
      <Item className="flex items-center gap-3">
        <h1 className="font-display font-bold text-[24px] flex items-center gap-2.5"><BrainCircuit className="text-cyan" /> Training</h1>
        <span className="text-[13px] text-slate-400">Active policy: guided Expected SARSA checkpoint · legacy {legacy} runs listed below for reference</span>
      </Item>
      <Item>
        <div className="rounded-xl border border-amber/40 bg-amber/[.06] px-4 py-2.5 text-[12.5px] text-slate-300">
          <b className="text-amber">Training runs from the command line only.</b> This page never starts or simulates training; it shows saved files linked from
          <code className="mx-1">experiments/omnistock_rl/active_checkpoint.json</code>.
          Train: <code>python -m app.training.guided_rl train …</code> · evaluate on development seeds 960000–989999 ·
          promote: <code>python -m app.services.guided_registry RUN_DIR DEV_REPORT</code>. Online learning in the Simulation page only changes an isolated in-memory child copy.
        </div>
      </Item>
      <GuidedSection g={results?.guided_rl} loaded={session?.loaded_policy} />
      <Item className="flex items-center gap-3 mt-2">
        <h2 className="font-display font-bold text-[18px] text-slate-300">Legacy {legacy} runs</h2>
        <span className="text-[12.5px] text-slate-500">{tc ? `${tc.episodes.toLocaleString()} episodes per algorithm · 2 independent robot Q-tables + team reward · ε floor 0.08 · not the active guided checkpoint` : 'no legacy training results'}</span>
      </Item>
      <Item className="grid grid-cols-3 gap-4">
        <Panel title={`Legacy ${legacy} · success rate`}><>{keys.length ? <MultiLine data={succ} keys={keys} unit="%" /> : <Empty>No legacy curves.</Empty>}</></Panel>
        <Panel title={`Legacy ${legacy} · team reward`}><>{keys.length ? <MultiLine data={rew} keys={keys} /> : <Empty>No legacy curves.</Empty>}</></Panel>
        <Panel title={`Legacy ${legacy} · deliveries / episode`}><>{keys.length ? <MultiLine data={del} keys={keys} /> : <Empty>No legacy curves.</Empty>}</></Panel>
      </Item>
      <Item className="grid gap-4" style={{ gridTemplateColumns: '1fr 1.4fr' }}>
        <Panel title="Checkpoints">
          <table className="w-full text-[13.5px]">
            <thead className="text-slate-400 text-left"><tr><th className="py-1.5">Agent</th><th>Encoder</th><th>Status</th><th>Episodes</th><th>Q rows</th></tr></thead>
            <tbody>{agents.map(a => (
              <tr key={a.id} className="border-t border-blue/15" title={a.reason ?? undefined}>
                <td className="py-2 font-semibold" style={{ color: ALGO_COLORS[a.id] }}>{a.label}</td>
                <td className="text-slate-400">{a.encoder ?? '—'}</td>
                <td>{a.trained ? <span className="text-emerald">ready</span> : <span className="text-danger">unavailable</span>}</td>
                <td>{a.episodes?.toLocaleString() ?? (a.id.startsWith('ensemble') ? 'members' : '—')}</td>
                <td>{a.q_table_size?.toLocaleString() ?? '—'}</td>
              </tr>))}</tbody>
          </table>
        </Panel>
        <Panel title={`Legacy ${legacy} evaluation (200 fixed seeds, greedy)`}>
          {ev ? (
            <table className="w-full text-[13px]">
              <thead className="text-slate-400 text-left"><tr><th className="py-1.5">Agent</th>{LEVELS.map(d => <th key={d} className="capitalize">{d} · team / R1 / R2</th>)}</tr></thead>
              <tbody>{Object.entries(ev).map(([k, v]) => (
                <tr key={k} className="border-t border-blue/15"><td className="py-2 font-semibold" style={{ color: ALGO_COLORS[k] }}>{ALGO_LABELS[k] ?? k}</td>
                  {LEVELS.map(d => <td key={d}>{pct(v[d].success_rate)} / {pct(v[d].robot_success_by_id?.robot_1)} / {pct(v[d].robot_success_by_id?.robot_2)}</td>)}</tr>))}</tbody>
            </table>
          ) : <Empty>No legacy evaluation results.</Empty>}
        </Panel>
      </Item>
    </Stagger>
  )
}
