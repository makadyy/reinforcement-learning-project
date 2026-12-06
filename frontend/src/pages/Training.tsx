import { useState } from 'react'
import { fmt, pct, useSim } from '../stores/sim'
import { ALGO_COLORS, ALGO_LABELS, AlgoCompare, Panel, TrainingChart } from '../components/widgets'

export default function TrainingPage({ analytics = false }: { analytics?: boolean }) {
  const { results, agents } = useSim()
  const [diff, setDiff] = useState('easy')
  const ev = results?.evaluation?.evaluation as Record<string, Record<string, any>> | undefined
  const tc = results?.training_curves
  return (
    <div className="flex flex-col gap-3 min-w-[1000px]">
      {!analytics && (
        <div className="grid grid-cols-3 gap-3">
          <Panel title="Success rate during training"><TrainingChart height={260} metric="success_rate" /></Panel>
          <Panel title="Team reward during training"><TrainingChart height={260} metric="avg_reward" /></Panel>
          <Panel title="Deliveries per episode"><TrainingChart height={260} metric="avg_deliveries" /></Panel>
        </div>
      )}
      {!analytics && (
        <Panel title="Checkpoints">
          <table className="w-full text-[13px]">
            <thead className="text-slate-400 text-left"><tr><th className="py-1">Agent</th><th>Status</th><th>Episodes</th><th>Visited states (Q rows)</th><th>Note</th></tr></thead>
            <tbody>{agents.map(a => (
              <tr key={a.id} className="border-t border-blue/15"><td className="py-1.5 font-semibold" style={{ color: ALGO_COLORS[a.id] }}>{a.label}</td>
                <td>{a.trained ? <span className="text-emerald">trained</span> : <span className="text-danger">missing</span>}</td>
                <td>{a.episodes ?? '—'}</td><td>{a.q_table_size?.toLocaleString() ?? '—'}</td><td className="text-slate-400">{a.reason ?? ''}</td></tr>))}</tbody>
          </table>
          <div className="text-[11.5px] text-slate-500 mt-2">Trained on <b>{tc?.train_difficulty ?? 'easy'}</b> for {tc?.episodes?.toLocaleString() ?? '—'} episodes with 2 robots sharing one policy (independent learners, parameter sharing). ε decays 1.0 → 0.05.</div>
        </Panel>
      )}
      <div className="flex gap-2 items-center">
        <span className="text-sm text-slate-400">Evaluation difficulty:</span>
        {['easy', 'medium', 'hard'].map(d => <button key={d} onClick={() => setDiff(d)} className={`btn-neon !py-1 capitalize ${diff === d ? '!border-cyan !bg-blue/40' : ''}`}>{d}</button>)}
        <span className="text-[11.5px] text-slate-500 ml-2">{results?.evaluation?.suite} · greedy policy · no exploration</span>
      </div>
      <div className="grid grid-cols-3 gap-3">
        <Panel title="Team success rate"><AlgoCompare height={240} difficulty={diff} metric="success_rate" /></Panel>
        <Panel title="Per-robot success rate"><AlgoCompare height={240} difficulty={diff} metric="robot_success_rate" /></Panel>
        <Panel title="Average team reward"><AlgoCompare height={240} difficulty={diff} metric="avg_reward" /></Panel>
      </div>
      {ev && (
        <Panel title="Evaluation table">
          <table className="w-full text-[13px]">
            <thead className="text-slate-400 text-left"><tr><th className="py-1">Agent</th>{['easy', 'medium', 'hard'].map(d => <th key={d} className="capitalize">{d}: team / robot / reward / deliveries</th>)}</tr></thead>
            <tbody>{Object.entries(ev).map(([k, v]) => (
              <tr key={k} className="border-t border-blue/15"><td className="py-1.5 font-semibold" style={{ color: ALGO_COLORS[k] }}>{ALGO_LABELS[k] ?? k}</td>
                {['easy', 'medium', 'hard'].map(d => <td key={d}>{pct(v[d].success_rate)} / {pct(v[d].robot_success_rate)} / {fmt(v[d].avg_reward)} / {fmt(v[d].avg_deliveries, 2)}</td>)}</tr>))}</tbody>
          </table>
        </Panel>
      )}
    </div>
  )
}
