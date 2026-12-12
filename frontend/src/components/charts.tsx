import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export const ALGO_COLORS: Record<string, string> = {
  q_learning: '#18e7ff', sarsa: '#ee4ddb', expected_sarsa: '#28e8a1', ensemble: '#ffb648', ensemble_vote: '#9560ff',
  expected_sarsa_guided: '#b6ff3b', hierarchical_smdp: '#ff7ab8',
}
export const ALGO_LABELS: Record<string, string> = {
  q_learning: 'Q-Learning', sarsa: 'SARSA', expected_sarsa: 'Expected SARSA', ensemble: 'Ensemble (Q-avg)', ensemble_vote: 'Ensemble (vote)',
  expected_sarsa_guided: 'Guided Expected SARSA (se-2.1)', hierarchical_smdp: 'Hierarchical RL (Options/SMDP)',
}
const tip = { background: '#0a1430', border: '1px solid rgba(64,130,255,.5)', borderRadius: 10, fontSize: 12, color: '#e8eeff' }
const axis = { stroke: '#8a9bc4', fontSize: 12, tickLine: false, axisLine: { stroke: '#2a4a90' } }

/** Single-series trend (05_training_analytics): cyan line, glowing dots, gradient fill, value badge. */
export function TrendChart({ data, x, y, unit = '', height = 260, color = '#18e7ff', badge, xFmt, yFmt, domain }: {
  data: any[]; x: string; y: string; unit?: string; height?: number; color?: string; badge?: string | null
  xFmt?: (v: any) => string; yFmt?: (v: any) => string; domain?: [number, number]
}) {
  const id = `g-${y}-${color.slice(1)}`
  return (
    <div className="relative">
      {badge && <span className="absolute right-2 -top-1 z-10 font-display font-extrabold text-[17px] px-3.5 py-1 rounded-full text-emerald border border-emerald/70 bg-emerald/10 shadow-[0_0_16px_rgba(40,232,161,.45)]">{badge}</span>}
      <ResponsiveContainer width="100%" height={height}>
        <AreaChart data={data} margin={{ top: 22, right: 14, left: -6, bottom: 0 }}>
          <defs>
            <linearGradient id={id} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={color} stopOpacity={0.38} /><stop offset="1" stopColor={color} stopOpacity={0} /></linearGradient>
          </defs>
          <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
          <XAxis dataKey={x} {...axis} tickFormatter={xFmt} minTickGap={24} />
          <YAxis {...axis} unit={unit} tickFormatter={yFmt} domain={domain} width={52} />
          <Tooltip contentStyle={tip} />
          <Area type="monotone" dataKey={y} stroke={color} strokeWidth={2.6} fill={`url(#${id})`} animationDuration={900}
            dot={{ r: 3, fill: color, stroke: '#cffbff', strokeWidth: 1 }} activeDot={{ r: 5 }} style={{ filter: `drop-shadow(0 0 6px ${color})` }} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}

export function MultiLine({ data, keys, height = 240, unit = '', colors, labels, xFmt = v => `${v / 1000}k`, domain }: {
  data: any[]; keys: string[]; height?: number; unit?: string
  colors?: Record<string, string>; labels?: Record<string, string>; xFmt?: (v: any) => string; domain?: [number, number]
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
        <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
        <XAxis dataKey="episode" {...axis} tickFormatter={xFmt} />
        <YAxis {...axis} unit={unit} width={50} domain={domain} />
        <Tooltip contentStyle={tip} labelFormatter={v => `Episode ${v}`} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {keys.map(k => <Line key={k} dataKey={k} name={labels?.[k] ?? ALGO_LABELS[k] ?? k} stroke={colors?.[k] ?? ALGO_COLORS[k]} dot={false} strokeWidth={2.2} isAnimationActive={false} />)}
      </LineChart>
    </ResponsiveContainer>
  )
}

export function AlgoBars({ data, height = 230, unit = '%' }: { data: { key: string; name: string; value: number }[]; height?: number; unit?: string }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 10, left: -8, bottom: 0 }}>
        <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
        <XAxis dataKey="name" {...axis} interval={0} fontSize={11} />
        <YAxis {...axis} unit={unit} width={48} />
        <Tooltip contentStyle={tip} cursor={{ fill: 'rgba(52,120,255,.1)' }} />
        <Bar dataKey="value" radius={[7, 7, 0, 0]} isAnimationActive={false}>
          {data.map(d => <Cell key={d.key} fill={ALGO_COLORS[d.key] ?? '#3478ff'} style={{ filter: `drop-shadow(0 0 6px ${ALGO_COLORS[d.key] ?? '#3478ff'})` }} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}
