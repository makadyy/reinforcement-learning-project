import { useSim } from '../stores/sim'
import { Omni, Panel, SimControls, VoicePanel } from '../components/widgets'

export function VoicePage() {
  return (
    <div className="grid gap-3 max-w-5xl" style={{ gridTemplateColumns: '280px 1fr' }}>
      <Omni />
      <div className="flex flex-col gap-3">
        <VoicePanel big />
        <Panel title="Supported commands">
          <ul className="text-[13px] text-slate-300 list-disc pl-5 space-y-1">
            <li>start simulation · pause · resume · reset</li><li>show robot status</li><li>increase / decrease difficulty · set difficulty to hard</li>
          </ul>
          <p className="text-[12px] text-slate-500 mt-3">The spec's voice extension (MFCC features + GMM-HMM command recognizer) is <b className="text-amber">not implemented</b> in this build. The mic button uses the browser's built-in speech recognition only as an input method; the commands are parsed by the backend assistant endpoint.</p>
        </Panel>
      </div>
    </div>
  )
}

const ALGOS = [
  ['Q-Learning', 'Off-policy TD control. Target: r + γ·max_a′ Q(s′,a′). Learns the greedy policy while exploring with ε-greedy.'],
  ['SARSA', 'On-policy TD control. Target: r + γ·Q(s′,a′) with a′ the action actually taken. Learns safer paths under exploration.'],
  ['Expected SARSA', 'Target: r + γ·Σ π(a′|s′)Q(s′,a′). Lower variance than SARSA; on-policy expectation over the ε-greedy policy.'],
  ['Ensemble (Q-average)', 'Averages the Q-rows of the three trained agents (only agents that visited the state) and acts greedily on the mean.'],
  ['Ensemble (majority vote)', 'Each agent votes for its greedy action; ties broken by the averaged Q-value.'],
]
export function AlgorithmsPage() {
  return (
    <div className="grid grid-cols-2 gap-3 max-w-6xl">
      {ALGOS.map(([t, d]) => <Panel key={t} title={t}><p className="text-[13px] text-slate-300 leading-relaxed">{d}</p></Panel>)}
      <Panel title="Shared setup">
        <ul className="text-[13px] text-slate-300 list-disc pl-5 space-y-1">
          <li>State encoder se-1.1: position, carrying, target direction (9), battery band (4), 7 local hazard cells (3 each) → 7,558,272 states, sparse Q dict.</li>
          <li>8 actions: 4 moves, pickup, drop, charge, wait. Invalid actions masked.</li>
          <li>Potential-based reward shaping during training only; evaluation uses raw rewards.</li>
        </ul>
      </Panel>
    </div>
  )
}

export function SettingsPage() {
  return <div className="grid grid-cols-2 gap-3 max-w-4xl"><SimControls /><Panel title="Notes"><p className="text-[13px] text-slate-300">Difficulty is set from the sidebar. Settings apply to the next episode; speed applies immediately.</p></Panel></div>
}

export function AboutPage() {
  const { extensions } = useSim()
  return (
    <div className="max-w-4xl flex flex-col gap-3">
      <Panel title="About OMNISTOCK">
        <p className="text-[13.5px] text-slate-300 leading-relaxed">A multi-robot warehouse simulator where two autonomous mobile robots learn, with tabular reinforcement learning, to pick packages, deliver them before their deadlines, recharge, and avoid forklifts, blockages and charger outages. The backend (FastAPI) runs the environment and the trained policies; this dashboard renders the live state as a 3D digital twin over a WebSocket.</p>
      </Panel>
      <Panel title="Extension status">
        <table className="w-full text-[13px]"><tbody>{Object.entries(extensions).map(([k, v]) => (
          <tr key={k} className="border-t border-blue/15"><td className="py-1.5 capitalize">{k.replace(/_/g, ' ')}</td><td className={v.status === 'implemented' ? 'text-emerald' : v.status === 'partial' ? 'text-amber' : 'text-slate-500'}>{v.status.replace('_', ' ')}</td><td className="text-slate-400">{v.note ?? ''}</td></tr>))}</tbody></table>
      </Panel>
    </div>
  )
}
