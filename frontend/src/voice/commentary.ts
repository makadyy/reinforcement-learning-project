/**
 * Simulation commentary: turns REAL simulation state changes into candidate utterances with a priority.
 * It never invents causes: every sentence is built from the snapshot, the backend events or the
 * active configuration. Whether a candidate is actually spoken is decided by the SpeechScheduler.
 *
 * Priority guide
 *   critical – collisions, depleted battery, a robot's run ending in failure
 *   high     – pickups/deliveries, low battery, missed deadlines, a blocked aisle on a robot's route,
 *              a robot finishing its queue, the episode summary
 *   normal   – episode start, a robot starting a new leg, charging, detected stalls, difficulty changes
 *   low      – routine movement / cleared events (never spoken)
 */
import type { RobotView, SimConfig, SimEvent, Snapshot } from '../api/client'
import type { Utterance } from './scheduler'

const AGENT: Record<string, string> = {
  q_learning: 'Q-learning', sarsa: 'SARSA', expected_sarsa: 'Expected SARSA',
  ensemble: 'the Q-averaging ensemble', ensemble_vote: 'the majority-vote ensemble',
}
const name = (id?: string | null) => (id ? `Robot ${id.slice(-1)}` : 'A robot')
const pick = <T,>(arr: T[], n: number) => arr[n % arr.length]

type Mem = { pos: string; target: string | null; status: string; anim: string; still: number; carrying: boolean; pathLen: number }

export class Commentator {
  private mem = new Map<string, Mem>()
  private variant = 0
  private lastStep = -1
  private lastSeed: number | null = null

  reset() { this.mem.clear(); this.lastStep = -1; this.lastSeed = null }

  /** Feed one new snapshot plus the events that arrived with it. */
  observe(snap: Snapshot | null, fresh: SimEvent[], config: SimConfig | null, episode: number): Utterance[] {
    const out: Utterance[] = []
    const v = () => this.variant++

    // ---------------------------------------------------------------- backend events
    for (const e of fresh) {
      const r = snap?.robots.find(x => x.id === e.robot_id)
      switch (e.type) {
        case 'episode_start': {
          const pk = snap?.packages.length
          out.push({ priority: 'normal', key: 'episode_start', mood: 'GREETING', cooldownMs: 40_000,
            text: `Episode ${episode} is starting on ${snap?.difficulty ?? config?.difficulty ?? 'the current'} difficulty with ${AGENT[config?.agent ?? ''] ?? 'the trained policy'}.` +
              (pk ? ` ${pk} packages to deliver.` : '') })
          this.reset()
          break
        }
        case 'package_picked_up': {
          const tgt = r?.target?.name
          out.push({ priority: 'high', key: `pick:${e.robot_id}`, mood: 'EXPLAINING', robot: e.robot_id, cooldownMs: 6_000,
            text: pick([
              `${name(e.robot_id)} collected its package${tgt ? ` and is heading to delivery zone ${tgt}` : ''}.`,
              `Package collected by ${name(e.robot_id)}.${tgt ? ` Next stop: ${tgt}.` : ''}`,
            ], v()) })
          break
        }
        case 'package_delivered': {
          const left = snap?.packages.filter(p => p.robot_id === e.robot_id && p.state !== 'delivered').length
          out.push({ priority: 'high', key: `deliver:${e.robot_id}`, mood: 'CELEBRATING', robot: e.robot_id, cooldownMs: 6_000,
            text: pick([
              `Delivery complete. ${name(e.robot_id)} dropped off its package${left ? `, ${left} to go` : ''}.`,
              `${name(e.robot_id)} delivered a package${left === 0 ? ' and has cleared its queue' : left ? `. ${left} remaining` : ''}.`,
            ], v()) })
          break
        }
        case 'collision': {
          const both = /each other/i.test(e.message)
          out.push({ priority: 'critical', key: 'collision', mood: 'WARNING', cooldownMs: 8_000,
            text: both ? 'Collision! The two robots ran into each other. Both runs are stopped for this episode.'
              : `Collision! ${name(e.message.match(/robot_(\d)/)?.[0] ?? e.robot_id)} was hit by a forklift and is out for this episode.` })
          break
        }
        case 'battery_warning':
          out.push({ priority: 'high', key: `battery:${e.robot_id}`, mood: 'WARNING', robot: e.robot_id, cooldownMs: 40_000,
            text: `${name(e.robot_id)} is down to ${r?.battery_pct ?? 20} percent battery. It needs a charger soon.` })
          break
        case 'battery_depleted':
          out.push({ priority: 'critical', key: `depleted:${e.robot_id}`, mood: 'WARNING', robot: e.robot_id,
            text: `${name(e.robot_id)} has run out of battery and stopped.` })
          break
        case 'deadline_missed':
          out.push({ priority: 'high', key: `deadline:${e.robot_id}`, mood: 'WARNING', robot: e.robot_id, cooldownMs: 30_000,
            text: `A delivery deadline was missed. ${e.message.replace(/^Package/, 'Package')}.` })
          break
        case 'aisle_blocked': {
          const cell = e.message.match(/\((\d+), (\d+)\)/)
          const hit = cell && snap ? snap.robots.filter(x => this.wasOnPath(x.id, +cell[1], +cell[2])) : []
          if (hit.length) {
            out.push({ priority: 'high', key: 'aisle_blocked', mood: 'WARNING', cooldownMs: 12_000,
              text: `An aisle on ${name(hit[0].id)}'s route is blocked. Its shortest path is now ${Math.max(0, hit[0].path.length - 1)} steps.` })
          } else {
            out.push({ priority: 'normal', key: 'aisle_blocked', mood: 'WARNING', cooldownMs: 30_000, text: 'An aisle has been blocked. No robot route is affected right now.' })
          }
          break
        }
        case 'charger_outage': {
          const id = e.message.match(/Charger (\w+)/)?.[1]
          const low = snap?.robots.find(x => x.status === 'active' && x.battery_pct <= 35)
          out.push({ priority: low ? 'high' : 'normal', key: 'charger_outage', mood: 'WARNING', cooldownMs: 30_000,
            text: `Charger ${id ?? ''} is offline.${low ? ` ${name(low.id)} is at ${low.battery_pct} percent, so the other charger matters now.` : ''}` })
          break
        }
        case 'difficulty_changed':
          out.push({ priority: 'normal', key: 'difficulty', mood: 'EXPLAINING', text: e.message.replace('Adaptive env:', 'Adaptive difficulty:') + '.' })
          break
        case 'event_cleared':
          out.push({ priority: 'low', key: 'cleared', text: e.message })
          break
      }
    }

    // ---------------------------------------------------------------- state transitions from snapshots
    if (snap) {
      if (this.lastSeed != null && snap.seed !== this.lastSeed) this.mem.clear()
      this.lastSeed = snap.seed
      const advanced = snap.step !== this.lastStep
      this.lastStep = snap.step
      for (const r of snap.robots) {
        const m = this.mem.get(r.id)
        const pos = `${r.x},${r.y}`
        const tgt = r.target?.name ?? null
        if (m && advanced) {
          // a new leg started (target changed while still active)
          if (r.status === 'active' && tgt && tgt !== m.target && tgt.startsWith('P')) {
            out.push({ priority: 'normal', key: `leg:${r.id}`, mood: 'EXPLAINING', robot: r.id, cooldownMs: 20_000,
              text: pick([
                `${name(r.id)} is starting its next task: pick-up at ${tgt}, ${Math.max(0, r.path.length - 1)} steps away.`,
                `New task for ${name(r.id)}. Heading to ${tgt}.`,
              ], v()) })
          }
          // charging started (the policy chose CHARGE on a charger)
          if (r.anim === 'charging' && m.anim !== 'charging') {
            out.push({ priority: 'normal', key: `charge:${r.id}`, mood: 'EXPLAINING', robot: r.id, cooldownMs: 45_000,
              text: `${name(r.id)} stopped to recharge at ${r.battery_pct} percent battery.` })
          }
          // robot run ended
          if (m.status === 'active' && r.status !== 'active') {
            if (r.status === 'finished') {
              out.push({ priority: 'high', key: `done:${r.id}`, mood: 'CELEBRATING', robot: r.id,
                text: `${name(r.id)} has finished all of its packages. ${r.deliveries} delivered, reward ${r.total_reward.toFixed(0)}.` })
            } else if (r.status === 'timeout') {
              out.push({ priority: 'high', key: `timeout:${r.id}`, mood: 'WARNING', robot: r.id,
                text: `${name(r.id)} ran out of time with ${r.deliveries} deliveries.` })
            }
            // crashed / depleted are already announced by their events
          }
          // stalled: same cell, not charging / handling a package
          const still = r.status === 'active' && pos === m.pos && !['charging', 'picking_up', 'delivering'].includes(r.anim)
          const count = still ? m.still + 1 : 0
          if (count === 10) {
            out.push({ priority: 'normal', key: `stall:${r.id}`, mood: 'WARNING', robot: r.id, cooldownMs: 45_000,
              text: `${name(r.id)} has not moved for 10 steps. Its policy keeps choosing ${r.last_action === 'WAIT' ? 'to wait' : r.last_action.toLowerCase()}${r.target ? ` while ${r.path.length - 1} steps from ${r.target.name}` : ''}.` })
          }
          this.mem.set(r.id, { pos, target: tgt, status: r.status, anim: r.anim, still: count, carrying: r.carrying, pathLen: r.path.length })
        } else if (!m) {
          this.mem.set(r.id, { pos, target: tgt, status: r.status, anim: r.anim, still: 0, carrying: r.carrying, pathLen: r.path.length })
        }
      }
    }
    return out
  }

  private wasOnPath(id: string, x: number, y: number) {
    // memory keeps only the length; the live snapshot path is already re-planned, so check the current robot target corridor
    return this.mem.has(id) && this.pathCells.get(id)?.has(`${x},${y}`) === true
  }

  private pathCells = new Map<string, Set<string>>()
  /** Remember each robot's planned cells BEFORE applying the next snapshot (called by the store). */
  rememberPaths(snap: Snapshot | null) {
    if (!snap) return
    for (const r of snap.robots as RobotView[]) this.pathCells.set(r.id, new Set(r.path.map(c => `${c[0]},${c[1]}`)))
  }
}
