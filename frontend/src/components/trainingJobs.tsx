/* Training Management: backend training/evaluation jobs, candidates, and the promotion gate.
   Everything here is a backend process; the browser only submits requests and renders the
   job files the API returns (progress.done/total, progress.curve, recent episodes, log tail). */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type Candidate, type EvalSplit, type PromoteResult, type TrainingJob, type TrainRequest } from '../api/client'
import { useSim } from '../stores/sim'
import { Chip, Empty, Panel } from './ui'
import { Notice } from './policy'
import { ciText, LEVEL_COLORS, LEVELS } from './evidence'

const tip = { background: '#0a1430', border: '1px solid rgba(64,130,255,.5)', borderRadius: 10, fontSize: 12, color: '#e8eeff' }
const axis = { stroke: '#8a9bc4', fontSize: 11, tickLine: false, axisLine: { stroke: '#2a4a90' } }
const STATUS_TONE: Record<string, 'blue' | 'green' | 'amber' | 'violet' | 'red'> = {
  queued: 'blue', running: 'violet', paused: 'amber', succeeded: 'green', failed: 'red', cancelled: 'red',
}
const ACTIVE = new Set(['queued', 'running', 'paused'])
const SPLIT_LABEL: Record<EvalSplit, string> = { development: 'Development', promotion_gate: 'Promotion gate', final_holdout_v2: 'Final holdout v2' }

/** Polls GET /training/jobs (faster while a job is active). Progress values are the API's, never client timers. */
export function useTrainingJobs() {
  const [jobs, setJobs] = useState<TrainingJob[]>([])
  const [maxRunning, setMax] = useState<number | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [loaded, setLoaded] = useState(false)
  const refresh = useCallback(async () => {
    try {
      const r = await api.jobs()
      setJobs(r.jobs); setMax(r.max_running); setErr(null)
    } catch (e: any) { setErr(e.message ?? String(e)) } finally { setLoaded(true) }
  }, [])
  const active = jobs.some(j => ACTIVE.has(j.status))
  useEffect(() => {
    refresh()
    const t = window.setInterval(refresh, active ? 1500 : 6000)
    return () => window.clearInterval(t)
  }, [refresh, active])
  return { jobs, maxRunning, err, loaded, refresh }
}

function useCandidates(deps: unknown) {
  const [cands, setCands] = useState<Candidate[]>([])
  const [err, setErr] = useState<string | null>(null)
  const refresh = useCallback(async () => {
    try { setCands((await api.candidates()).candidates); setErr(null) } catch (e: any) { setErr(e.message ?? String(e)) }
  }, [])
  useEffect(() => { refresh() }, [refresh, deps])
  return { cands, err, refresh }
}

/* ================================================================ train form */
function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return <label className="text-[12px] text-slate-400 flex flex-col gap-1">{label}{children}</label>
}

function TrainForm({ onSubmitted }: { onSubmitted: () => void }) {
  const [f, setF] = useState<TrainRequest>({ kind: 'train', family: 'compact', algorithm: 'expected_sarsa', num_robots: 1, episodes: 1500, seed: 301, alpha: 0.1, gamma: 0.99, schedule: 'easy,medium,hard,hard' })
  const [msg, setMsg] = useState<{ tone: 'error' | 'info'; text: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const set = <K extends keyof TrainRequest>(k: K, v: TrainRequest[K]) => setF(p => ({ ...p, [k]: v }))
  const submit = async () => {
    setBusy(true)
    try {
      const body: TrainRequest = { ...f, algorithm: f.family === 'compact' ? f.algorithm : undefined }
      const j = await api.submitJob(body)
      setMsg({ tone: 'info', text: `Job ${j.id} submitted (${j.status}). It runs as a backend process.` })
      onSubmitted()
    } catch (e: any) { setMsg({ tone: 'error', text: `${e.code ? `${e.code}: ` : ''}${e.message}` }) } finally { setBusy(false) }
  }
  return (
    <div className="flex flex-col gap-2.5">
      <div className="grid grid-cols-4 gap-2.5">
        <Field label="Family">
          <select className="neon" value={f.family} onChange={e => set('family', e.target.value as TrainRequest['family'])}>
            <option value="compact">compact (tabular)</option><option value="hrl">hrl (Options/SMDP)</option>
          </select>
        </Field>
        <Field label="Algorithm">
          <select className="neon" value={f.algorithm ?? ''} disabled={f.family !== 'compact'} onChange={e => set('algorithm', e.target.value as TrainRequest['algorithm'])}>
            <option value="q_learning">Q-Learning</option><option value="sarsa">SARSA</option><option value="expected_sarsa">Expected SARSA</option>
          </select>
        </Field>
        <Field label="Robots">
          <select className="neon" value={f.num_robots} onChange={e => set('num_robots', +e.target.value as 1 | 2)}>
            <option value={1}>1 · solo</option><option value={2}>2 · paired</option>
          </select>
        </Field>
        <Field label="Episodes (1–20000)"><input className="neon" type="number" min={1} max={20000} value={f.episodes} onChange={e => set('episodes', +e.target.value)} /></Field>
        <Field label="Seed (1–99999)"><input className="neon" type="number" min={1} max={99999} value={f.seed} onChange={e => set('seed', +e.target.value)} /></Field>
        <Field label="α (0–1]"><input className="neon" type="number" step={0.01} min={0.001} max={1} value={f.alpha} onChange={e => set('alpha', +e.target.value)} /></Field>
        <Field label="γ (0–1]"><input className="neon" type="number" step={0.01} min={0.001} max={1} value={f.gamma} onChange={e => set('gamma', +e.target.value)} /></Field>
        <Field label="Schedule (comma list)"><input className="neon" value={f.schedule} onChange={e => set('schedule', e.target.value)} /></Field>
      </div>
      <div className="flex items-center gap-3">
        <button className="btn-primary !px-5 !py-2 !text-[14px]" disabled={busy} onClick={submit}>Submit training job</button>
        <span className="text-[11.5px] text-slate-500">Writes a NEW candidate under experiments/omnistock_rl/checkpoints; nothing is promoted automatically.{f.family === 'hrl' && ' α/γ/schedule are ignored by the HRL trainer.'}</span>
      </div>
      {msg && <Notice tone={msg.tone}>{msg.text}</Notice>}
    </div>
  )
}

/* ================================================================ job card */
function JobCurve({ job }: { job: TrainingJob }) {
  const data = job.progress.curve.map(p => ({ episode: p.episode, success: +(100 * p.success_rate).toFixed(1), ret: +p.avg_return.toFixed(2) }))
  if (data.length < 2) return <div className="text-[11.5px] text-slate-500 py-3">The curve appears after the worker reports episodes (rolling 50-episode window from progress.jsonl).</div>
  return (
    <div className="grid grid-cols-2 gap-2">
      <div>
        <div className="text-[11px] text-slate-400">Success rate · rolling 50 (training, exploration on)</div>
        <ResponsiveContainer width="100%" height={130}>
          <AreaChart data={data} margin={{ top: 6, right: 6, left: -18, bottom: 0 }}>
            <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
            <XAxis dataKey="episode" {...axis} minTickGap={24} /><YAxis {...axis} unit="%" domain={[0, 100]} />
            <Tooltip contentStyle={tip} labelFormatter={v => `Episode ${v}`} />
            <Area dataKey="success" name="success %" stroke="#28e8a1" fill="#28e8a133" strokeWidth={2} isAnimationActive={false} dot={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div>
        <div className="text-[11px] text-slate-400">Average return · rolling 50</div>
        <ResponsiveContainer width="100%" height={130}>
          <LineChart data={data} margin={{ top: 6, right: 6, left: -12, bottom: 0 }}>
            <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
            <XAxis dataKey="episode" {...axis} minTickGap={24} /><YAxis {...axis} />
            <Tooltip contentStyle={tip} labelFormatter={v => `Episode ${v}`} />
            <Line dataKey="ret" name="avg return" stroke="#18e7ff" strokeWidth={2} isAnimationActive={false} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function describeRequest(r: TrainingJob['request']) {
  if (r.kind === 'train') return `train · ${r.family ?? 'compact'}${r.algorithm ? ` · ${r.algorithm}` : ''} · ${r.num_robots === 1 ? 'solo' : 'paired'} · ${r.episodes} ep · seed ${r.seed}${r.family !== 'hrl' ? ` · α ${r.alpha} γ ${r.gamma} · ${r.schedule}` : ''}`
  return `evaluate · ${r.ensemble ? `${r.ensemble} over ${(r.members ?? []).length} members` : r.checkpoint} · split ${r.split}`
}

export function EvalSummary({ summary }: { summary: Record<string, { team_count: number; n: number; team_ci95: [number, number] }> }) {
  return (
    <div className="flex gap-4 flex-wrap text-[12px]">
      {LEVELS.map(l => summary[l] ? <span key={l}><span className="capitalize" style={{ color: LEVEL_COLORS[l] }}>{l}</span> team <b>{summary[l].team_count}/{summary[l].n}</b>
        <span className="text-slate-500 text-[11px]"> CI {ciText(summary[l].team_ci95)}</span></span> : null)}
    </div>
  )
}

function JobCard({ job, onChange }: { job: TrainingJob; onChange: () => void }) {
  const [open, setOpen] = useState(ACTIVE.has(job.status))
  const [err, setErr] = useState<string | null>(null)
  const p = job.progress
  const total = p.total ?? null
  const frac = total ? Math.min(1, p.done / total) : null
  const act = async (a: 'pause' | 'resume' | 'cancel') => {
    try { await api.controlJob(job.id, a); setErr(null); onChange() } catch (e: any) { setErr(e.message) }
  }
  const res = job.result as any
  return (
    <div className="rounded-xl border border-blue/25 bg-white/[.02] p-3">
      <div className="flex items-center gap-2 flex-wrap">
        <Chip tone={STATUS_TONE[job.status] ?? 'blue'} className="!py-0.5 uppercase !text-[11px]">{job.status}</Chip>
        <code className="text-[11.5px] text-slate-400">{job.id}</code>
        <span className="text-[12.5px] text-slate-200 truncate">{describeRequest(job.request)}</span>
        <span className="ml-auto flex gap-1.5">
          {job.status === 'running' && <button className="btn-neon !py-1 !px-2.5 !text-[12px]" onClick={() => act('pause')}>Pause</button>}
          {job.status === 'paused' && <button className="btn-neon !py-1 !px-2.5 !text-[12px]" onClick={() => act('resume')}>Resume</button>}
          {ACTIVE.has(job.status) && <button className="btn-neon !py-1 !px-2.5 !text-[12px] text-danger" onClick={() => act('cancel')}>Cancel</button>}
          <button className="btn-neon !py-1 !px-2.5 !text-[12px]" onClick={() => setOpen(o => !o)}>{open ? 'Hide' : 'Details'}</button>
        </span>
      </div>
      {job.request.kind === 'train' && (
        <div className="mt-2">
          <div className="flex justify-between text-[11.5px] text-slate-400">
            <span>{p.done.toLocaleString()} / {total?.toLocaleString() ?? '—'} episodes{p.last?.elapsed_s != null ? ` · ${p.last.elapsed_s}s elapsed (worker clock)` : ''}</span>
            <span>{p.last ? `last: ep ${p.last.episode ?? p.done} · ${p.last.difficulty ?? ''} · ${p.last.success ? 'success' : 'fail'} · return ${p.last.return}` : 'no episodes reported yet'}</span>
          </div>
          <div className="h-2 rounded-full bg-white/10 mt-1 overflow-hidden">
            <div className="h-full rounded-full bg-cyan shadow-[0_0_8px_#18e7ff] transition-[width] duration-500" style={{ width: `${frac == null ? 0 : 100 * frac}%` }} />
          </div>
        </div>
      )}
      {job.error && <div className="mt-2"><Notice tone="error">{job.error}</Notice></div>}
      {err && <div className="mt-2"><Notice tone="error">{err}</Notice></div>}
      {job.events.filter(e => e.event === 'checkpoint_saved').map((e, i) => <div key={i} className="text-[11.5px] text-emerald mt-1">checkpoint saved: <code>{e.path}</code></div>)}
      {res?.checkpoint_dir && <div className="text-[11.5px] text-slate-300 mt-1">Candidate: <code>{res.checkpoint_dir}</code> (not promoted)</div>}
      {res?.report && <div className="mt-1.5"><div className="text-[11.5px] text-slate-300">Report <code>{res.report}</code></div>{res.summary && <EvalSummary summary={res.summary} />}</div>}
      {open && (
        <div className="mt-2.5 flex flex-col gap-2.5">
          {job.request.kind === 'train' && <JobCurve job={job} />}
          {p.recent.length > 0 && (
            <div className="max-h-[180px] overflow-auto scroll-thin">
              <table className="w-full text-[11.5px]">
                <thead className="text-slate-400 text-left"><tr><th className="font-normal">#</th><th className="font-normal">Difficulty</th><th className="font-normal">ε</th><th className="font-normal">Success</th><th className="font-normal">Return</th><th className="font-normal">Deliveries</th><th className="font-normal">Q rows</th></tr></thead>
                <tbody>{[...p.recent].reverse().map((r, i) => (
                  <tr key={i} className="border-t border-blue/10"><td className="py-0.5">{r.episode ?? r.done}</td><td className="capitalize">{r.difficulty ?? '—'}</td><td>{r.epsilon ?? '—'}</td>
                    <td className={r.success ? 'text-emerald' : 'text-slate-400'}>{r.success ? 'yes' : 'no'}</td><td>{r.return}</td><td>{r.deliveries ?? '—'}</td><td>{r.q_rows?.toLocaleString() ?? '—'}</td></tr>
                ))}</tbody>
              </table>
            </div>
          )}
          <div>
            <div className="text-[11px] text-slate-400 mb-1">Worker log (tail)</div>
            <pre className="text-[10.5px] text-slate-300 bg-black/30 border border-blue/20 rounded-lg p-2 max-h-[160px] overflow-auto scroll-thin whitespace-pre-wrap">{job.log_tail || '(empty)'}</pre>
          </div>
          <div className="text-[10.5px] text-slate-500">created {job.created_at}{job.started_at ? ` · started ${job.started_at}` : ''}{job.finished_at ? ` · finished ${job.finished_at}` : ''}</div>
        </div>
      )}
    </div>
  )
}

/* ================================================================ evaluation workflow */
function EvaluationWorkflow({ cands, candErr, jobs, onSubmitted }: { cands: Candidate[]; candErr: string | null; jobs: TrainingJob[]; onSubmitted: () => void }) {
  const [msg, setMsg] = useState<{ tone: 'error' | 'info'; text: string } | null>(null)
  const [ens, setEns] = useState<{ strategy: 'q_average' | 'majority_vote'; members: string[]; split: EvalSplit }>({ strategy: 'q_average', members: ['', '', ''], split: 'development' })
  const evalJobsFor = (path: string) => jobs.filter(j => j.request.kind === 'evaluate' && j.request.checkpoint === path)
  const run = async (c: Candidate, split: EvalSplit) => {
    if (split === 'final_holdout_v2' && !window.confirm(`Final holdout v2 is evaluated ONCE per checkpoint, after all tuning.\nRun it now for ${c.name}?`)) return
    try {
      const hrl = (c.algorithm ?? '').includes('hierarchical') || c.name.includes('hrl')
      const j = await api.submitJob({ kind: 'evaluate', family: hrl ? 'hrl' : 'compact', checkpoint: c.path, split })
      setMsg({ tone: 'info', text: `Evaluation job ${j.id} submitted: ${c.name} on ${split}.` }); onSubmitted()
    } catch (e: any) { setMsg({ tone: 'error', text: `${e.code ? `${e.code}: ` : ''}${e.message}` }) }
  }
  const runEnsemble = async () => {
    try {
      const j = await api.submitJob({ kind: 'evaluate', ensemble: ens.strategy, members: ens.members, split: ens.split })
      setMsg({ tone: 'info', text: `Ensemble evaluation job ${j.id} submitted.` }); onSubmitted()
    } catch (e: any) { setMsg({ tone: 'error', text: `${e.code ? `${e.code}: ` : ''}${e.message}` }) }
  }
  return (
    <div className="flex flex-col gap-3">
      {msg && <Notice tone={msg.tone}>{msg.text}</Notice>}
      {candErr ? <Empty>Could not load candidates: {candErr}</Empty> : !cands.length ? <Empty>No candidate checkpoints under experiments/omnistock_rl/checkpoints.</Empty> : (
        <table className="w-full text-[12.5px]">
          <thead className="text-slate-400 text-left"><tr><th className="font-normal py-1">Candidate</th><th className="font-normal">Algorithm</th><th className="font-normal">Encoder</th><th className="font-normal">Robots</th><th className="font-normal">Episodes · seed</th><th className="font-normal">Reports on disk</th><th className="font-normal">Run evaluation (backend job)</th></tr></thead>
          <tbody>{cands.map(c => {
            const ej = evalJobsFor(c.path)
            return (
              <tr key={c.path} className="border-t border-blue/15 align-top">
                <td className="py-1.5 font-display font-bold">{c.name}</td><td>{c.algorithm ?? '—'}</td><td className="text-slate-300">{c.encoder ?? '—'}</td>
                <td>{c.num_robots === 1 ? 'solo' : c.num_robots === 2 ? 'paired' : c.num_robots}</td>
                <td>{c.training_episodes?.toLocaleString() ?? '—'} · {c.training_seed ?? '—'}</td>
                <td className="text-[11px] text-slate-400">{c.reports.length ? c.reports.map(r => <div key={r}><code>{r}</code></div>) : 'none'}
                  {ej.filter(j => ACTIVE.has(j.status)).map(j => <div key={j.id} className="text-violet-300">{j.request.split}: {j.status}</div>)}</td>
                <td>
                  <div className="flex flex-col gap-1">
                    <button className="btn-neon !py-0.5 !px-2 !text-[11.5px]" onClick={() => run(c, 'development')}>Development</button>
                    <button className="btn-neon !py-0.5 !px-2 !text-[11.5px]" onClick={() => run(c, 'promotion_gate')}>Promotion gate</button>
                    <button className="btn-neon !py-0.5 !px-2 !text-[11.5px] !border-amber/60 text-amber" onClick={() => run(c, 'final_holdout_v2')} title="Final holdout v2: run once per checkpoint, after tuning">Final holdout v2 · run once, after tuning</button>
                  </div>
                </td>
              </tr>
            )
          })}</tbody>
        </table>
      )}
      <div className="rounded-xl border border-blue/25 p-2.5">
        <div className="text-[12.5px] font-display font-bold text-slate-200 mb-1.5">Ensemble evaluation (3 members, same robot count)</div>
        <div className="grid grid-cols-5 gap-2 items-end">
          <Field label="Strategy"><select className="neon" value={ens.strategy} onChange={e => setEns(p => ({ ...p, strategy: e.target.value as any }))}><option value="q_average">Q-average</option><option value="majority_vote">Majority vote</option></select></Field>
          {[0, 1, 2].map(i => (
            <Field key={i} label={`Member ${i + 1}`}>
              <select className="neon" value={ens.members[i]} onChange={e => setEns(p => ({ ...p, members: p.members.map((m, k) => (k === i ? e.target.value : m)) }))}>
                <option value="">—</option>{cands.map(c => <option key={c.path} value={c.path}>{c.name} ({c.algorithm}, {c.num_robots === 1 ? 'solo' : 'paired'})</option>)}
              </select>
            </Field>))}
          <Field label="Split"><select className="neon" value={ens.split} onChange={e => setEns(p => ({ ...p, split: e.target.value as EvalSplit }))}>
            {(Object.keys(SPLIT_LABEL) as EvalSplit[]).map(s => <option key={s} value={s}>{SPLIT_LABEL[s]}{s === 'final_holdout_v2' ? ' (run once, after tuning)' : ''}</option>)}</select></Field>
        </div>
        <button className="btn-neon !py-1 !px-3 !text-[12.5px] mt-2" disabled={ens.members.some(m => !m)} onClick={runEnsemble}>Run ensemble evaluation</button>
      </div>
      <div className="text-[11px] text-slate-500">Development = tuning and comparison. Promotion gate = once per candidate, for the promotion decision. Final holdout v2 = once per final candidate after all tuning; the backend refuses a second final run for the same checkpoint identity.</div>
    </div>
  )
}

/* ================================================================ promotion gate */
const PROMOTABLE = ['q_learning', 'sarsa', 'expected_sarsa', 'expected_sarsa_guided', 'hierarchical_smdp'] as const

function PromotionPanel({ cands }: { cands: Candidate[] }) {
  const { agents, refreshAgents, refreshPolicies } = useSim()
  const [policy, setPolicy] = useState<string>('expected_sarsa')
  const [robots, setRobots] = useState<1 | 2>(1)
  const [ckpt, setCkpt] = useState('')
  const [dev, setDev] = useState('')
  const [gate, setGate] = useState('')
  const [fin, setFin] = useState('')
  const [dry, setDry] = useState<{ key: string; res: PromoteResult } | null>(null)
  const [done, setDone] = useState<PromoteResult | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const cand = cands.find(c => c.path === ckpt)
  const pool = cands.filter(c => c.num_robots === robots)
  const reports = (prefix: string) => (cand?.reports ?? []).filter(r => r.startsWith(`eval/${prefix}__`))
  const key = JSON.stringify([policy, robots, ckpt, dev, gate, fin])
  const body = () => ({ policy_id: policy, num_robots: robots, checkpoint: ckpt, development_report: dev, promotion_gate_report: gate, ...(fin ? { final_report: fin } : {}) })
  const check = async () => {
    setBusy(true); setDone(null)
    try { setDry({ key, res: await api.promote({ ...body(), confirm: false }) }); setErr(null) } catch (e: any) { setDry(null); setErr(`${e.code ? `${e.code}: ` : ''}${e.message}`) } finally { setBusy(false) }
  }
  const confirm = async () => {
    setBusy(true)
    try {
      const r = await api.promote({ ...body(), confirm: true })
      setDone(r); setErr(null)
      if (r.promoted) { refreshAgents(); refreshPolicies() }
    } catch (e: any) { setErr(`${e.code ? `${e.code}: ` : ''}${e.message}`) } finally { setBusy(false) }
  }
  const canConfirm = dry?.key === key && dry.res.eligible && !done?.promoted
  const label = (id: string) => agents.find(a => a.id === id)?.label ?? id
  return (
    <div className="flex flex-col gap-2.5">
      <div className="grid grid-cols-3 gap-2.5">
        <Field label="Policy id"><select className="neon" value={policy} onChange={e => setPolicy(e.target.value)}>{PROMOTABLE.map(p => <option key={p} value={p}>{label(p)}</option>)}</select></Field>
        <Field label="Robot count"><select className="neon" value={robots} onChange={e => { setRobots(+e.target.value as 1 | 2); setCkpt(''); setDev(''); setGate(''); setFin('') }}>
          <option value={1}>1 · solo</option><option value={2}>2 · paired</option></select></Field>
        <Field label="Candidate checkpoint"><select className="neon" value={ckpt} onChange={e => { setCkpt(e.target.value); setDev(''); setGate(''); setFin('') }}>
          <option value="">—</option>{pool.map(c => <option key={c.path} value={c.path}>{c.name} · {c.algorithm} · {c.encoder}</option>)}</select></Field>
        <Field label="Development report"><select className="neon" value={dev} onChange={e => setDev(e.target.value)}><option value="">—</option>{reports('development').map(r => <option key={r} value={r}>{r}</option>)}</select></Field>
        <Field label="Promotion-gate report"><select className="neon" value={gate} onChange={e => setGate(e.target.value)}><option value="">—</option>{reports('promotion_gate').map(r => <option key={r} value={r}>{r}</option>)}</select></Field>
        <Field label="Final report (optional)"><select className="neon" value={fin} onChange={e => setFin(e.target.value)}><option value="">none</option>{reports('final_holdout_v2').map(r => <option key={r} value={r}>{r}</option>)}</select></Field>
      </div>
      {ckpt && !reports('development').length && <div className="text-[11.5px] text-amber">No development report on disk for this candidate yet: run the development evaluation first.</div>}
      {ckpt && !reports('promotion_gate').length && <div className="text-[11.5px] text-amber">No promotion-gate report on disk for this candidate yet.</div>}
      <div className="flex gap-2 items-center">
        <button className="btn-neon !py-1.5 !px-3 !text-[13px]" disabled={busy || !ckpt || !dev || !gate} onClick={check}>1 · Check eligibility (dry run)</button>
        <button className="btn-primary !py-1.5 !px-4 !text-[13px]" disabled={busy || !canConfirm} onClick={confirm}
          title={canConfirm ? 'Writes the variant manifest (hash-bound)' : 'Run an eligible dry run with these exact inputs first'}>2 · Confirm promotion</button>
      </div>
      {err && <Notice tone="error">{err}</Notice>}
      {dry && (
        <div className={`rounded-lg border px-3 py-2 text-[12.5px] ${dry.res.eligible ? 'border-emerald/50 bg-emerald/[.06]' : 'border-danger/50 bg-danger/[.06]'}`}>
          <b className={dry.res.eligible ? 'text-emerald' : 'text-danger'}>{dry.res.eligible ? 'Eligible' : 'Not eligible'}</b>
          {dry.key !== key && <span className="text-amber ml-2">(inputs changed since this check: re-run it)</span>}
          <ul className="list-disc pl-5 mt-1 text-slate-300">{dry.res.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
        </div>
      )}
      {done && (
        <div className="rounded-lg border border-emerald/50 bg-emerald/[.06] px-3 py-2 text-[12.5px]">
          <b className={done.promoted ? 'text-emerald' : 'text-danger'}>{done.promoted ? 'Promoted' : 'Not promoted'}</b>
          {done.manifest && <pre className="text-[10.5px] text-slate-300 mt-1 max-h-[140px] overflow-auto scroll-thin">{JSON.stringify(done.manifest, null, 2)}</pre>}
        </div>
      )}
      <div className="text-[11px] text-slate-500">The paired guided variant (ft51b) is the certified baseline and cannot be replaced here; ensembles are composed from promoted members by the backend CLI.</div>
    </div>
  )
}

/* ================================================================ section */
export function TrainingManagement() {
  const { jobs, maxRunning, err, loaded, refresh } = useTrainingJobs()
  const finishedCount = useMemo(() => jobs.filter(j => !ACTIVE.has(j.status)).length, [jobs])
  const { cands, err: candErr, refresh: refreshCands } = useCandidates(finishedCount)
  const evalResults = jobs.filter(j => j.request.kind === 'evaluate' && j.status === 'succeeded' && (j.result as any)?.report)
  return (
    <>
      <Panel title="Training Management · backend jobs" right={<span className="text-[11px] text-slate-400">runs in separate backend processes, not in the browser{maxRunning != null ? ` · max ${maxRunning} concurrent` : ''}</span>}>
        <TrainForm onSubmitted={refresh} />
      </Panel>
      <Panel title="Jobs" right={<button className="btn-neon !py-1 !px-2.5 !text-[12px]" onClick={refresh}>Refresh</button>}>
        {err && <Notice tone="error">Could not load GET /training/jobs: {err}</Notice>}
        {loaded && !err && !jobs.length && <Empty>No training or evaluation jobs yet.</Empty>}
        <div className="flex flex-col gap-2">{jobs.map(j => <JobCard key={j.id} job={j} onChange={refresh} />)}</div>
      </Panel>
      <Panel title="Evaluation workflow · candidates" right={<button className="btn-neon !py-1 !px-2.5 !text-[12px]" onClick={refreshCands}>Refresh</button>}>
        <EvaluationWorkflow cands={cands} candErr={candErr} jobs={jobs} onSubmitted={refresh} />
        {evalResults.length > 0 && (
          <div className="mt-3">
            <div className="text-[12px] font-display font-bold text-slate-300 mb-1">Finished evaluation reports</div>
            <div className="flex flex-col gap-1.5">{evalResults.map(j => {
              const r = j.result as any
              return <div key={j.id} className="rounded-lg bg-white/[.03] border border-blue/20 px-2.5 py-1.5">
                <div className="text-[11.5px] text-slate-300"><b>{j.request.split}</b> · {j.request.ensemble ? `${j.request.ensemble} ensemble` : j.request.checkpoint} · <code>{r.report}</code></div>
                {r.summary && <EvalSummary summary={r.summary} />}
              </div>
            })}</div>
          </div>
        )}
      </Panel>
      <Panel title="Promotion gate" tone="amber" right={<span className="text-[11px] text-slate-400">dry run first, then explicit confirm</span>}>
        <PromotionPanel cands={cands} />
      </Panel>
    </>
  )
}
