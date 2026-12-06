import { useMemo, useState } from 'react'
import { ChartNoAxesCombined } from 'lucide-react'
import { fmt, pct, ROBOT_COLORS, useSim } from '../stores/sim'
import { AlgoBars, ALGO_COLORS, ALGO_LABELS, TrendChart } from '../components/charts'
import { EVENT_COLOR, EventList } from '../components/hud'
import { Empty, Item, Panel, Stagger, Tabs } from '../components/ui'

type Tab = 'performance' | 'robots' | 'events'
const ALGOS = ['q_learning', 'sarsa', 'expected_sarsa']

/** Analytics (05_training_analytics.png). Training curves, fixed-seed evaluation and the live session are kept separate. */
export default function AnalyticsPage() {
  const { results, snapshot, session, events } = useSim()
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
        <Tabs id="analytics" value={tab} onChange={setTab} tabs={[{ id: 'performance', label: 'Performance' }, { id: 'robots', label: 'Robots' }, { id: 'events', label: 'Events' }]} />
        {tab === 'performance' && (
          <div className="ml-auto flex gap-1.5">
            {ALGOS.map(a => <button key={a} onClick={() => setAlgo(a)} className={`btn-neon !py-1.5 !text-[13px] ${algo === a ? 'active' : ''}`} style={algo === a ? { borderColor: ALGO_COLORS[a] } : undefined}>{ALGO_LABELS[a]}</button>)}
          </div>
        )}
      </Item>

      {tab === 'performance' && (<>
        <Item className="grid grid-cols-2 gap-4">
          <Panel title="Success Rate Trend" right={<span className="text-[11.5px] text-slate-400">training · {ALGO_LABELS[algo]} · 250-ep windows</span>}>
            {series.length ? <TrendChart data={series} x="episode" y="success" unit="%" domain={[0, 100]} height={290} badge={last ? `${last.success.toFixed(1)}%` : null} xFmt={v => `${v / 1000}k`} />
              : <Empty>No training curve. Run <code>python -m app.training.train</code>.</Empty>}
          </Panel>
          <Panel title="Reward Trend" right={<span className="text-[11.5px] text-slate-400">avg team reward / episode</span>}>
            {series.length ? <TrendChart data={series} x="episode" y="reward" height={290} badge={last ? `${last.reward >= 0 ? '+' : ''}${last.reward.toFixed(1)}` : null} xFmt={v => `${v / 1000}k`} />
              : <Empty>No training curve.</Empty>}
          </Panel>
        </Item>
        <Item className="flex items-center gap-2">
          <span className="text-[13px] text-slate-400">Evaluation difficulty</span>
          {['easy', 'medium', 'hard'].map(d => <button key={d} onClick={() => setDiff(d)} className={`btn-neon !py-1 capitalize ${diff === d ? 'active' : ''}`}>{d}</button>)}
          <span className="text-[12px] text-slate-500 ml-2">{results?.evaluation?.suite ?? '—'} · greedy policy · raw rewards (no shaping)</span>
        </Item>
        <Item className="grid grid-cols-2 gap-4">
          <Panel title="Team success (both robots finish)">
            {ev ? <AlgoBars data={Object.entries(ev).map(([k, v]) => ({ key: k, name: ALGO_LABELS[k].replace('Ensemble ', 'Ens. '), value: +(100 * v[diff].success_rate).toFixed(1) }))} /> : <Empty>No evaluation results.</Empty>}
          </Panel>
          <Panel title="Average team reward">
            {ev ? <AlgoBars unit="" data={Object.entries(ev).map(([k, v]) => ({ key: k, name: ALGO_LABELS[k].replace('Ensemble ', 'Ens. '), value: +v[diff].avg_reward.toFixed(1) }))} /> : <Empty>No evaluation results.</Empty>}
          </Panel>
        </Item>
      </>)}

      {tab === 'robots' && (
        <Item className="grid grid-cols-2 gap-4">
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
          <Panel title="Per-robot success in evaluation" className="col-span-2" right={<span className="text-[11.5px] text-slate-400">share of robots that finished all packages · {diff}</span>}>
            {ev ? <AlgoBars data={Object.entries(ev).map(([k, v]) => ({ key: k, name: ALGO_LABELS[k], value: +(100 * v[diff].robot_success_rate).toFixed(1) }))} /> : <Empty>No evaluation results.</Empty>}
          </Panel>
          <Panel title="Live session" className="col-span-2">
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
