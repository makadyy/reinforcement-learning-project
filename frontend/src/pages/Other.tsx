import { useSim } from '../stores/sim'
import { Item, Panel, Stagger } from '../components/ui'

const ALGOS = [
  ['Q-Learning', 'Off-policy TD control. Target r + γ·max Q(s′,a′). Learns the greedy policy while exploring ε-greedily.'],
  ['SARSA', 'On-policy TD control. Target r + γ·Q(s′,a′) with a′ the action actually taken — safer under exploration.'],
  ['Expected SARSA', 'Target r + γ·Σ π(a′|s′)Q(s′,a′): the expectation over the ε-greedy policy. Lower variance than SARSA.'],
  ['Ensemble (Q-average)', 'Averages the Q-rows of the three agents that visited the state and acts greedily on the mean.'],
  ['Ensemble (majority vote)', 'Each agent votes for its greedy action; ties broken by the averaged Q-value.'],
]

export function AlgorithmsPage() {
  return (
    <Stagger className="grid grid-cols-2 gap-4 max-w-6xl">
      {ALGOS.map(([t, d]) => <Item key={t}><Panel title={t} className="h-full"><p className="text-[14px] text-slate-300 leading-relaxed">{d}</p></Panel></Item>)}
      <Item><Panel title="Shared setup" className="h-full">
        <ul className="text-[13.5px] text-slate-300 list-disc pl-5 space-y-1.5">
          <li>Encoder se-1.1: position, carrying, target direction, battery band, 7 local hazard cells → 7,558,272 states (sparse Q dict).</li>
          <li>8 actions with invalid-action masking.</li>
          <li>Potential-based shaping in training only; evaluation uses raw rewards.</li>
        </ul>
      </Panel></Item>
    </Stagger>
  )
}

export function SettingsPage() {
  const { config, configure, agents } = useSim()
  return (
    <Stagger className="grid grid-cols-2 gap-4 max-w-5xl">
      <Item><Panel title="Simulation">
        <label className="text-[13px] text-slate-300 flex justify-between">Speed <b>{config?.speed ?? 4} ticks/s</b></label>
        <input type="range" className="neon w-full" min={1} max={20} value={config?.speed ?? 4} onChange={e => configure({ speed: +e.target.value })} />
        <label className="text-[13px] text-slate-300 block mt-3">Policy
          <select className="neon w-full mt-1" value={config?.agent ?? 'ensemble'} onChange={e => configure({ agent: e.target.value })}>
            {agents.map(a => <option key={a.id} value={a.id} disabled={!a.trained}>{a.label}</option>)}
          </select>
        </label>
        <label className="text-[13px] text-slate-300 block mt-3">Robots
          <select className="neon w-full mt-1" value={config?.num_robots ?? 2} onChange={e => configure({ num_robots: +e.target.value })}>
            <option value={1}>1 robot</option><option value={2}>2 robots</option>
          </select>
        </label>
      </Panel></Item>
      <Item><Panel title="Extensions">
        {[['Online learning', 'online_learning'], ['Adaptive difficulty', 'adaptive_difficulty']].map(([l, k]) => (
          <label key={k} className="flex items-center gap-3 py-2 text-[14px]">
            <input type="checkbox" checked={!!(config as any)?.[k]} onChange={e => configure({ [k]: e.target.checked } as any)} className="w-4 h-4 accent-cyan-400" />{l}
          </label>
        ))}
        <p className="text-[12px] text-slate-500 mt-2">Difficulty is set from the sidebar. Changes apply from the next episode; speed applies immediately.</p>
      </Panel></Item>
    </Stagger>
  )
}

export function AboutPage() {
  const { extensions } = useSim()
  return (
    <Stagger className="max-w-4xl flex flex-col gap-4">
      <Item><Panel title="About OMNISTOCK">
        <p className="text-[14px] text-slate-300 leading-relaxed">Two autonomous mobile robots learn with tabular RL to pick packages, deliver them before their deadlines, recharge, and avoid forklifts, blocked aisles and charger outages. The Python backend is the single source of truth; this interface renders its confirmed snapshots as a 3D digital twin and a standalone 2D simulator.</p>
      </Panel></Item>
      <Item><Panel title="Extension status">
        <table className="w-full text-[14px]"><tbody>{Object.entries(extensions).map(([k, v]) => (
          <tr key={k} className="border-t border-blue/15"><td className="py-2 capitalize">{k.replace(/_/g, ' ')}</td>
            <td className={v.status === 'implemented' ? 'text-emerald' : v.status === 'partial' ? 'text-amber' : 'text-slate-500'}>{v.status.replace('_', ' ')}</td>
            <td className="text-slate-400">{v.note ?? ''}</td></tr>))}</tbody></table>
      </Panel></Item>
    </Stagger>
  )
}
