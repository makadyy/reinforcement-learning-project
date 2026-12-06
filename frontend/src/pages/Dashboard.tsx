import { BrainCircuit, Trophy } from 'lucide-react'
import { AlgoCompare, BonusTiles, EventLog, KpiRow, MiniMap, Omni, Panel, RobotInspector, SimControls, TrainingChart, VoicePanel, WarehouseView } from '../components/widgets'

export default function Dashboard() {
  return (
    <div className="flex flex-col gap-3 min-w-[1100px]">
      <div className="grid gap-3" style={{ gridTemplateColumns: '250px minmax(0,1fr) 290px' }}>
        <Omni />
        <div className="flex flex-col gap-3 min-w-0">
          <KpiRow />
          <WarehouseView height={480} />
        </div>
        <div className="flex flex-col gap-3">
          <MiniMap />
          <RobotInspector />
        </div>
      </div>
      <div className="grid gap-3" style={{ gridTemplateColumns: 'minmax(0,1.25fr) minmax(0,1fr) 250px 250px minmax(0,1fr)' }}>
        <Panel title="Training Progress" icon={<BrainCircuit size={16} />} right={<span className="text-[10.5px] text-slate-500">success rate · easy</span>}>
          <TrainingChart height={210} />
        </Panel>
        <Panel title="Algorithm Comparison" icon={<Trophy size={16} />} right={<span className="text-[10.5px] text-slate-500">200 fixed seeds · easy</span>}>
          <AlgoCompare height={210} />
        </Panel>
        <SimControls />
        <VoicePanel />
        <EventLog height={214} />
      </div>
      <BonusTiles />
    </div>
  )
}
