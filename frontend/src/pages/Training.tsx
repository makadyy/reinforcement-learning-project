import { useMemo } from 'react'
import { BrainCircuit } from 'lucide-react'
import { pct, useSim } from '../stores/sim'
import { ALGO_COLORS, ALGO_LABELS, MultiLine } from '../components/charts'
import { Empty, Item, Panel, Stagger } from '../components/ui'

export default function TrainingPage() {
  const { results, agents } = useSim()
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
  return (
    <Stagger className="frame min-h-full min-w-[1100px] p-4 flex flex-col gap-4">
      <Item className="flex items-center gap-3">
        <h1 className="font-display font-bold text-[24px] flex items-center gap-2.5"><BrainCircuit className="text-cyan" /> Training</h1>
        <span className="text-[13px] text-slate-400">{tc ? `${tc.episodes.toLocaleString()} episodes per algorithm · 2 independent robot Q-tables + team reward · ε floor 0.08` : 'no training results'}</span>
      </Item>
      <Item className="grid grid-cols-3 gap-4">
        <Panel title="Success rate"><>{keys.length ? <MultiLine data={succ} keys={keys} unit="%" /> : <Empty>No curves.</Empty>}</></Panel>
        <Panel title="Team reward"><>{keys.length ? <MultiLine data={rew} keys={keys} /> : <Empty>No curves.</Empty>}</></Panel>
        <Panel title="Deliveries / episode"><>{keys.length ? <MultiLine data={del} keys={keys} /> : <Empty>No curves.</Empty>}</></Panel>
      </Item>
      <Item className="grid gap-4" style={{ gridTemplateColumns: '1fr 1.4fr' }}>
        <Panel title="Checkpoints">
          <table className="w-full text-[13.5px]">
            <thead className="text-slate-400 text-left"><tr><th className="py-1.5">Agent</th><th>Status</th><th>Episodes</th><th>Q rows</th></tr></thead>
            <tbody>{agents.map(a => (
              <tr key={a.id} className="border-t border-blue/15">
                <td className="py-2 font-semibold" style={{ color: ALGO_COLORS[a.id] }}>{a.label}</td>
                <td>{a.trained ? <span className="text-emerald">ready</span> : <span className="text-danger">missing</span>}</td>
                <td>{a.episodes?.toLocaleString() ?? (a.id.startsWith('ensemble') ? 'members' : '—')}</td>
                <td>{a.q_table_size?.toLocaleString() ?? '—'}</td>
              </tr>))}</tbody>
          </table>
        </Panel>
        <Panel title="Evaluation (200 fixed seeds, greedy)">
          {ev ? (
            <table className="w-full text-[13px]">
              <thead className="text-slate-400 text-left"><tr><th className="py-1.5">Agent</th>{['easy', 'medium', 'hard'].map(d => <th key={d} className="capitalize">{d} · team / R1 / R2</th>)}</tr></thead>
              <tbody>{Object.entries(ev).map(([k, v]) => (
                <tr key={k} className="border-t border-blue/15"><td className="py-2 font-semibold" style={{ color: ALGO_COLORS[k] }}>{ALGO_LABELS[k] ?? k}</td>
                  {['easy', 'medium', 'hard'].map(d => <td key={d}>{pct(v[d].success_rate)} / {pct(v[d].robot_success_by_id?.robot_1)} / {pct(v[d].robot_success_by_id?.robot_2)}</td>)}</tr>))}</tbody>
            </table>
          ) : <Empty>No evaluation results.</Empty>}
        </Panel>
      </Item>
    </Stagger>
  )
}
