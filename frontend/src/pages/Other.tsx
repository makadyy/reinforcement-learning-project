import { useSim } from '../stores/sim'
import { Item, Panel, Stagger } from '../components/ui'
import { AdaptiveStatus, PolicyHud, SimConfigPanel } from '../components/policy'

const ALGOS = [
  ['Q-Learning', 'Off-policy TD control. Target r + γ·max Q(s′,a′). Learns the greedy policy while exploring ε-greedily.'],
  ['SARSA', 'On-policy TD control. Target r + γ·Q(s′,a′) with a′ the action actually taken — safer under exploration.'],
  ['Expected SARSA', 'Target r + γ·Σ π(a′|s′)Q(s′,a′): the expectation over the ε-greedy policy. Lower variance than SARSA.'],
  ['Ensemble (Q-average)', 'Averages the Q-rows of the three agents that visited the state and acts greedily on the mean.'],
  ['Ensemble (majority vote)', 'Each agent votes for its greedy action; ties broken by the averaged Q-value.'],
  ['Hierarchical RL (Options/SMDP)', 'A manager picks temporally extended options (SMDP Q-learning over option durations); per-option workers pick primitive actions until the option terminates.'],
]

export function AlgorithmsPage() {
  return (
    <Stagger className="grid grid-cols-2 gap-4 max-w-6xl">
      {ALGOS.map(([t, d]) => <Item key={t}><Panel title={t} className="h-full"><p className="text-[14px] text-slate-300 leading-relaxed">{d}</p></Panel></Item>)}
      <Item><Panel title="Cooperative setup" className="h-full">
        <ul className="text-[13.5px] text-slate-300 list-disc pl-5 space-y-1.5">
          <li>Encoder se-1.3 includes task and charging targets, 10 battery bands, recent movement/progress, teammate position/state and target conflicts.</li>
          <li>Independent sparse Q-table per robot, with local reward plus a shared team reward signal.</li>
          <li>8 actions with action masking; charge-station safety gate and active task-target reservation.</li>
          <li>Candidate checkpoints are promoted only after fixed held-out multi-seed evaluation shows at least 5% team success and 10% success from each robot over 200 held-out seeds.</li>
        </ul>
      </Panel></Item>
    </Stagger>
  )
}

export function SettingsPage() {
  const { config, configure, session } = useSim()
  return (
    <Stagger className="grid gap-4 max-w-6xl" style={{ gridTemplateColumns: 'minmax(0,1.6fr) minmax(0,1fr)' }}>
      <Item><Panel title="Simulation policy" right={<span className="text-[11px] text-slate-400">backend model registry</span>}>
        <SimConfigPanel />
      </Panel></Item>
      <Item className="flex flex-col gap-4">
        <Panel title="Speed">
          <label className="text-[13px] text-slate-300 flex justify-between">Speed <b>{config?.speed ?? '—'} ticks/s</b></label>
          <input type="range" className="neon w-full" min={1} max={20} value={config?.speed ?? 4} disabled={!config} onChange={e => configure({ speed: +e.target.value })} />
        </Panel>
        <Panel title="Running now">
          <PolicyHud />
        </Panel>
        <Panel title="Adaptive difficulty">
          <AdaptiveStatus a={session?.adaptive} />
        </Panel>
      </Item>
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
