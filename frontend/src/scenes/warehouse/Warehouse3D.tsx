import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Html, Line, MeshReflectorMaterial, OrbitControls, RoundedBox } from '@react-three/drei'
import { Bloom, EffectComposer } from '@react-three/postprocessing'
import { createContext, Suspense, useContext, useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import type { Layout, RobotView, Snapshot } from '../../api/client'
import { ROBOT_COLORS } from '../../stores/sim'
import { RobotModel } from '../../three/RobotModel'

/** DATA_MODELS §coordinates: origin top-left, x → east, y → south. 3D maps x → world X, y → world Z. */
const GRID_SIZE = 16
const GRID_HALF = GRID_SIZE / 2
const cell = (x: number, y: number, h = 0) => new THREE.Vector3(x - (GRID_SIZE - 1) / 2, h, y - (GRID_SIZE - 1) / 2)
const HEADING: Record<string, number> = { UP: Math.PI, DOWN: 0, LEFT: -Math.PI / 2, RIGHT: Math.PI / 2 }
const glow = (c: string, k = 2) => new THREE.Color(c).multiplyScalar(k)

export type CamView = 'cinematic' | 'top' | 'focus' | 'hero'

/* ================================================================ instancing helper */
type Item = { p: [number, number, number]; s: [number, number, number]; c?: string }
function Boxes({ items, material, castShadow = false }: { items: Item[]; material: THREE.Material; castShadow?: boolean }) {
  const ref = useRef<THREE.InstancedMesh>(null)
  useLayoutEffect(() => {
    const m = ref.current
    if (!m) return
    const o = new THREE.Object3D()
    const col = new THREE.Color()
    items.forEach((it, i) => {
      o.position.set(...it.p); o.scale.set(...it.s); o.updateMatrix()
      m.setMatrixAt(i, o.matrix)
      if (it.c) m.setColorAt(i, col.set(it.c))
    })
    m.instanceMatrix.needsUpdate = true
    if (m.instanceColor) m.instanceColor.needsUpdate = true
  }, [items])
  return (
    <instancedMesh ref={ref} args={[undefined, undefined, items.length]} castShadow={castShadow} receiveShadow>
      <boxGeometry args={[1, 1, 1]} />
      <primitive object={material} attach="material" />
    </instancedMesh>
  )
}

const M = {
  upright: new THREE.MeshStandardMaterial({ color: '#2a63e8', metalness: 0.75, roughness: 0.3, emissive: '#0b2a8a', emissiveIntensity: 0.35 }),
  beam: new THREE.MeshStandardMaterial({ color: '#ff6417', metalness: 0.55, roughness: 0.4, emissive: '#6a1c00', emissiveIntensity: 0.3 }),
  deck: new THREE.MeshStandardMaterial({ color: '#2b3346', metalness: 0.8, roughness: 0.5 }),
  carton: new THREE.MeshStandardMaterial({ roughness: 0.88 }),
  pallet: new THREE.MeshStandardMaterial({ color: '#8a6538', roughness: 0.9 }),
  steel: new THREE.MeshStandardMaterial({ color: '#3a4458', metalness: 0.8, roughness: 0.35 }),
  wall: new THREE.MeshStandardMaterial({ color: '#0c1428', metalness: 0.3, roughness: 0.8 }),
  light: new THREE.MeshBasicMaterial({ color: glow('#dfe9ff', 2.4), toneMapped: false }),
  hazard: new THREE.MeshBasicMaterial({ color: '#ffc400' }),
}
const CARTONS = ['#c99a5e', '#b98a52', '#d4a96c', '#a97b45', '#ddb47a']
const rnd = (i: number) => { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x) }

/** Storage rack geometry for one footprint cell: blue uprights, orange beams, levels of cartons. */
function rackItems(cx: number, cz: number, seed: number, levels = [0.1, 0.56, 1.02], height = 1.48, depth = 0.9, big = false) {
  const up: Item[] = [], bm: Item[] = [], dk: Item[] = [], bx: Item[] = [], pl: Item[] = []
  for (const [dx, dz] of [[-0.45, -depth / 2], [0.45, -depth / 2], [-0.45, depth / 2], [0.45, depth / 2]])
    up.push({ p: [cx + dx, height / 2, cz + dz], s: [0.05, height, 0.05] })
  levels.forEach((h, j) => {
    for (const dz of [-depth / 2, depth / 2]) bm.push({ p: [cx, h + 0.05, cz + dz], s: [0.95, 0.06, 0.045] })
    dk.push({ p: [cx, h + 0.075, cz], s: [0.9, 0.015, depth - 0.04] })
    if (j === 0) pl.push({ p: [cx, h + 0.11, cz], s: [0.8, 0.05, depth - 0.12] })
    const n = 2 + Math.floor(rnd(seed + j) * 2)
    for (let k = 0; k < n; k++) {
      const r = rnd(seed * 3 + j * 7 + k)
      if (r < 0.12) continue
      const w = big ? 0.22 + r * 0.14 : 0.17 + r * 0.1, hh = big ? 0.2 + rnd(seed + k * 5 + j) * 0.22 : 0.13 + rnd(seed + k * 5 + j) * 0.14
      const x = cx - 0.32 + (k / Math.max(1, n - 1)) * 0.64
      bx.push({ p: [x, h + 0.09 + (j === 0 ? 0.05 : 0) + hh / 2, cz + (rnd(seed + k) - 0.5) * 0.2], s: [w, hh, big ? 0.3 + r * 0.25 : 0.24 + r * 0.14], c: CARTONS[Math.floor(r * 5)] })
    }
  })
  return { up, bm, dk, bx, pl }
}
type RackAcc = ReturnType<typeof rackItems>
const emptyAcc = (): RackAcc => ({ up: [], bm: [], dk: [], bx: [], pl: [] })
const merge = (acc: RackAcc, r: RackAcc) => { (Object.keys(acc) as (keyof RackAcc)[]).forEach(k => acc[k].push(...r[k])) }

function RackSet({ acc, shadows }: { acc: RackAcc; shadows: boolean }) {
  return (
    <group>
      <Boxes items={acc.up} material={M.upright} castShadow={shadows} />
      <Boxes items={acc.bm} material={M.beam} />
      <Boxes items={acc.dk} material={M.deck} />
      <Boxes items={acc.pl} material={M.pallet} />
      <Boxes items={acc.bx} material={M.carton} castShadow={shadows} />
    </group>
  )
}

function Racks({ shelves }: { shelves: number[][] }) {
  const acc = useMemo(() => {
    const a = emptyAcc()
    shelves.forEach(([x, y], i) => { const c = cell(x, y); merge(a, rackItems(c.x, c.z, i + 1)) })
    return a
  }, [shelves])
  return <RackSet acc={acc} shadows />
}

/* ================================================================ building (set dressing, not simulation data) */
function Building({ showCeiling }: { showCeiling: boolean }) {
  const deco = useMemo(() => {
    const a = emptyAcc()
    let s = 500
    for (const z of [-8.2, -10.2, -12.2]) for (let x = -11; x <= 11; x++) merge(a, rackItems(x + 0.5, z, s++, [0.13, 0.85, 1.57, 2.29], 3.0, 0.9, true))
    for (const x of [-8.4, 8.4, -10.4, 10.4]) for (let z = -6; z <= 5; z++) merge(a, rackItems(x, z + 0.5, s++, [0.13, 0.85, 1.57, 2.29], 3.0, 0.9, true))
    return a
  }, [])
  const columns = useMemo(() => {
    const out: Item[] = [], bands: Item[] = []
    for (const x of [-9, 9]) for (const z of [-8.5, -2.5, 2.5, 8.5]) {
      out.push({ p: [x, 3.8, z], s: [0.32, 7.6, 0.32] })
      bands.push({ p: [x, 0.35, z], s: [0.36, 0.7, 0.36] })
    }
    return { out, bands }
  }, [])
  // Re-spaced for the 16x16 floor: keep the original slim cool-white fixtures,
  // but spread them over the full operating area instead of clustering them centrally.
  const lights = useMemo(() => {
    const out: Item[] = []
    for (const z of [-6, -3, 0, 3, 6]) for (const x of [-6, -2, 2, 6]) {
      out.push({ p: [x, 7.35, z], s: [1.8, 0.075, 0.26] })
    }
    return out
  }, [])
  const ceilingLightPositions = useMemo(() =>
    [-5.5, 0, 5.5].flatMap(x => [-5.5, 0, 5.5].map(z => [x, z] as [number, number])), [])
  return (
    <group>
      <RackSet acc={deco} shadows={false} />
      <Boxes items={columns.out} material={M.steel} castShadow />
      <Boxes items={columns.bands} material={M.hazard} />
      <mesh position={[0, 3.5, -14]} material={M.wall}><boxGeometry args={[34, 7, 0.3]} /></mesh>
      <mesh position={[-13, 3.5, -2]} material={M.wall}><boxGeometry args={[0.3, 7, 26]} /></mesh>
      <mesh position={[13, 3.5, -2]} material={M.wall}><boxGeometry args={[0.3, 7, 26]} /></mesh>
      {[-9, -3, 3, 9].map(x => <mesh key={x} position={[x, 3.2, -13.8]}><boxGeometry args={[0.1, 4.5, 0.05]} /><meshBasicMaterial color={glow('#3478ff', 2.2)} toneMapped={false} /></mesh>)}
      {showCeiling && <Boxes items={lights} material={M.light} />}
      {showCeiling && ceilingLightPositions.map(([x, z], i) =>
        <pointLight key={i} position={[x, 6.85, z]} intensity={7.5} distance={9.5} color="#dce8ff" />
      )}
    </group>
  )
}

/* ================================================================ floor */
/** Procedural polished-concrete texture (02_simulation_3d.png floor): soft mottling, faint slab seams, light scuffs. */
function useConcreteTexture() {
  return useMemo(() => {
    const N = 1024, c = document.createElement('canvas'); c.width = c.height = N
    const g = c.getContext('2d')!
    g.fillStyle = '#9aa6bd'; g.fillRect(0, 0, N, N)
    let seed = 7
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647)
    for (let i = 0; i < 900; i++) {                        // large soft mottles
      const x = rnd() * N, y = rnd() * N, r = 20 + rnd() * 120, l = rnd() < 0.5 ? 255 : 40
      const gr = g.createRadialGradient(x, y, 0, x, y, r)
      gr.addColorStop(0, `rgba(${l},${l},${l + 10},${0.035 + rnd() * 0.04})`); gr.addColorStop(1, 'rgba(0,0,0,0)')
      g.fillStyle = gr; g.fillRect(x - r, y - r, 2 * r, 2 * r)
    }
    const img = g.getImageData(0, 0, N, N), d = img.data
    for (let i = 0; i < d.length; i += 4) { const n = (rnd() - 0.5) * 18; d[i] += n; d[i + 1] += n; d[i + 2] += n }   // fine grain
    g.putImageData(img, 0, 0)
    g.strokeStyle = 'rgba(30,40,60,.35)'; g.lineWidth = 2   // slab seams every 2 cells
    for (let k = 0; k <= 8; k++) { const t = (k * N) / 8; g.beginPath(); g.moveTo(t, 0); g.lineTo(t, N); g.moveTo(0, t); g.lineTo(N, t); g.stroke() }
    g.strokeStyle = 'rgba(255,255,255,.05)'; g.lineWidth = 1   // scuffs
    for (let i = 0; i < 160; i++) { const x = rnd() * N, y = rnd() * N, a = rnd() * Math.PI; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * 40, y + Math.sin(a) * 40); g.stroke() }
    const t = new THREE.CanvasTexture(c)
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; t.colorSpace = THREE.SRGBColorSpace
    return t
  }, [])
}

/** Soft rounded zone tint painted on the floor (pick-up = cyan, delivery = amber, charging = green). */
function useZoneTexture() {
  return useMemo(() => {
    const c = document.createElement('canvas'); c.width = c.height = 128
    const g = c.getContext('2d')!
    const gr = g.createRadialGradient(64, 64, 10, 64, 64, 64)
    gr.addColorStop(0, 'rgba(255,255,255,.9)'); gr.addColorStop(0.7, 'rgba(255,255,255,.35)'); gr.addColorStop(1, 'rgba(255,255,255,0)')
    g.fillStyle = gr; g.fillRect(0, 0, 128, 128)
    return new THREE.CanvasTexture(c)
  }, [])
}

function Floor({ layout }: { layout: Layout }) {
  const concrete = useConcreteTexture()
  const zone = useZoneTexture()
  const inner = useMemo(() => { const t = concrete.clone(); t.needsUpdate = true; t.repeat.set(1, 1); return t }, [concrete])
  const outer = useMemo(() => { const t = concrete.clone(); t.needsUpdate = true; t.repeat.set(5, 5); return t }, [concrete])
  const grid = useMemo(() => {
    const pts: number[] = []
    for (let i = 0; i <= GRID_SIZE; i++) pts.push(i - GRID_HALF, 0.006, -GRID_HALF, i - GRID_HALF, 0.006, GRID_HALF, -GRID_HALF, 0.006, i - GRID_HALF, GRID_HALF, 0.006, i - GRID_HALF)
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
    return g
  }, [])
  const dashes = useMemo(() => {
    const out: Item[] = []
    for (let i = 0; i < GRID_SIZE * 2; i++) {
      const t = -GRID_HALF + i * 0.5 + 0.12
      const edge = GRID_HALF + 0.12
      out.push({ p: [t, 0.008, -edge], s: [0.24, 0.005, 0.07] }, { p: [t, 0.008, edge], s: [0.24, 0.005, 0.07] })
      out.push({ p: [-edge, 0.008, t], s: [0.07, 0.005, 0.24] }, { p: [edge, 0.008, t], s: [0.07, 0.005, 0.24] })
    }
    return out
  }, [])
  const zones = useMemo(() => [
    ...layout.pickups.map(p => ({ ...p, c: '#18e7ff' })),
    ...layout.deliveries.map(p => ({ ...p, c: '#ffb648' })),
    ...layout.chargers.map(p => ({ ...p, c: '#28e8a1' })),
  ], [layout])
  return (
    <group>
      {/* outer warehouse floor, darker and fading into the fog */}
      <mesh rotation-x={-Math.PI / 2} position-y={-0.002} receiveShadow>
        <planeGeometry args={[60, 60]} />
        <MeshReflectorMaterial blur={[300, 90]} resolution={512} mixBlur={1} mixStrength={3.2} roughness={0.7} map={outer}
          depthScale={1} minDepthThreshold={0.4} maxDepthThreshold={1.3} color="#2a3550" metalness={0.45} mirror={0.35} />
      </mesh>
      {/* the single 16×16 operating area: brighter polished concrete with crisp reflections */}
      <mesh rotation-x={-Math.PI / 2} position-y={0.001} receiveShadow>
        <planeGeometry args={[GRID_SIZE, GRID_SIZE]} />
        <MeshReflectorMaterial blur={[220, 60]} resolution={1024} mixBlur={0.8} mixStrength={4.5} roughness={0.55} map={inner}
          depthScale={1.1} minDepthThreshold={0.35} maxDepthThreshold={1.25} color="#4a587a" metalness={0.5} mirror={0.5} />
      </mesh>
      {zones.map(z => (
        <mesh key={`${z.id}`} rotation-x={-Math.PI / 2} position={cell(z.x, z.y, 0.004)}>
          <planeGeometry args={[2.1, 2.1]} />
          <meshBasicMaterial map={zone} color={z.c} transparent opacity={0.22} depthWrite={false} blending={THREE.AdditiveBlending} toneMapped={false} />
        </mesh>
      ))}
      <lineSegments geometry={grid}><lineBasicMaterial color="#5f8bff" transparent opacity={0.13} /></lineSegments>
      <Boxes items={dashes} material={M.hazard} />
    </group>
  )
}

/* ================================================================ stations */
function HexPad({ x, y, color }: { x: number; y: number; color: string }) {
  const ring = useRef<THREE.Mesh>(null)
  useFrame(({ clock }) => {
    if (!ring.current) return
    const p = (clock.elapsedTime * 0.6) % 1
    ring.current.scale.setScalar(1 + p * 0.45)
    ;(ring.current.material as THREE.MeshBasicMaterial).opacity = 0.7 * (1 - p)
  })
  return (
    <group position={cell(x, y, 0.012)} rotation-x={-Math.PI / 2}>
      <mesh><circleGeometry args={[0.42, 6]} /><meshBasicMaterial color={color} transparent opacity={0.16} /></mesh>
      <mesh><ringGeometry args={[0.36, 0.43, 6]} /><meshBasicMaterial color={glow(color, 2.2)} toneMapped={false} /></mesh>
      <mesh ref={ring}><ringGeometry args={[0.4, 0.43, 6]} /><meshBasicMaterial color={glow(color, 2)} transparent toneMapped={false} /></mesh>
    </group>
  )
}

const LabelsCtx = createContext(true)
function StationLabel({ text, color, h = 1.25 }: { text: string; color: string; h?: number }) {
  if (!useContext(LabelsCtx)) return null
  return (
    <Html position={[0, h, 0]} center distanceFactor={10} zIndexRange={[10, 0]} style={{ pointerEvents: 'none' }}>
      <div className="font-display text-[13px] font-extrabold px-2 py-0.5 rounded-md whitespace-nowrap" style={{ color: '#fff', background: 'rgba(4,7,19,.78)', border: `1.5px solid ${color}`, boxShadow: `0 0 10px ${color}` }}>{text}</div>
    </Html>
  )
}

function PickupStation({ x, y, id }: { x: number; y: number; id: string }) {
  return (
    <group>
      <HexPad x={x} y={y} color="#18e7ff" />
      <group position={cell(x, y)}>
        <group position={[-0.62, 0, 0]}>
          <RoundedBox args={[0.32, 0.42, 0.86]} radius={0.03} position-y={0.21} material={M.steel} castShadow />
          <mesh position={[0, 0.425, 0]}><boxGeometry args={[0.3, 0.01, 0.84]} /><meshBasicMaterial color={glow('#18e7ff', 1.6)} toneMapped={false} /></mesh>
          <mesh position={[0, 0.54, 0.18]} material={M.carton}><boxGeometry args={[0.24, 0.22, 0.26]} /></mesh>
          <mesh position={[0, 0.52, -0.18]} material={M.carton}><boxGeometry args={[0.22, 0.18, 0.24]} /></mesh>
        </group>
        <StationLabel text={id} color="#18e7ff" />
      </group>
    </group>
  )
}

function DeliveryStation({ x, y, id }: { x: number; y: number; id: string }) {
  return (
    <group>
      <HexPad x={x} y={y} color="#ffb648" />
      <group position={cell(x, y)}>
        <group position={[0.6, 0, 0]}>
          {[-0.42, 0.42].map(z => <mesh key={z} position={[0, 0.7, z]} material={M.steel} castShadow><boxGeometry args={[0.08, 1.4, 0.08]} /></mesh>)}
          <mesh position={[0, 1.4, 0]} material={M.steel}><boxGeometry args={[0.1, 0.1, 0.92]} /></mesh>
          <mesh position={[-0.06, 1.4, 0]}><boxGeometry args={[0.02, 0.05, 0.86]} /><meshBasicMaterial color={glow('#ffb648', 2.4)} toneMapped={false} /></mesh>
          <RoundedBox args={[0.3, 0.3, 0.7]} radius={0.03} position-y={0.15} material={M.deck} />
        </group>
        <StationLabel text={id} color="#ffb648" h={1.7} />
      </group>
    </group>
  )
}

const BOLT = (() => {
  const s = new THREE.Shape()
  s.moveTo(0.04, 0.2); s.lineTo(-0.08, -0.01); s.lineTo(0.0, -0.01); s.lineTo(-0.04, -0.2); s.lineTo(0.09, 0.03); s.lineTo(0.01, 0.03); s.closePath()
  return new THREE.ShapeGeometry(s)
})()

function ChargerTower({ x, y, id, online }: { x: number; y: number; id: string; online: boolean }) {
  const c = online ? '#28e8a1' : '#ff4d70'
  const panel = useRef<THREE.MeshBasicMaterial>(null)
  useFrame(({ clock }) => { panel.current?.color.set(c).multiplyScalar(online ? 1.2 + Math.sin(clock.elapsedTime * 2) * 0.35 : (Math.sin(clock.elapsedTime * 8) > 0 ? 1.4 : 0.25)) })
  // tower stands just outside the grid boundary behind its pad (chargers sit on the top/bottom edge rows), so it never overlaps a docked robot
  return (
    <group>
      <HexPad x={x} y={y} color={c} />
      <group position={cell(x, y)}>
        <group position={[0, 0, y === 0 ? -0.8 : 0.8]} rotation-y={y === 0 ? 0 : Math.PI}>
          <RoundedBox args={[0.5, 1.3, 0.34]} radius={0.06} position-y={0.65} castShadow>
            <meshStandardMaterial color="#2a3142" metalness={0.75} roughness={0.3} />
          </RoundedBox>
          <mesh position={[0, 0.78, 0.172]}><planeGeometry args={[0.34, 0.8]} /><meshBasicMaterial ref={panel} toneMapped={false} transparent opacity={0.85} /></mesh>
          {[0.98, 0.6].map(h => <mesh key={h} position={[0, h, 0.176]} geometry={BOLT}><meshBasicMaterial color="#04160f" /></mesh>)}
          <mesh position={[0, 1.33, 0]}><boxGeometry args={[0.4, 0.04, 0.26]} /><meshBasicMaterial color={glow(c, 2.4)} toneMapped={false} /></mesh>
          <pointLight color={c} intensity={3} distance={2.6} position={[0, 0.8, 0.5]} />
        </group>
        <StationLabel text={`${id}${online ? '' : ' OFFLINE'}`} color={c} h={1.75} />
      </group>
    </group>
  )
}

/* ================================================================ dynamic obstacles (backend-driven) */
function Forklift({ x, y, nx, ny, tick, cargoState = 'empty' }: { x: number; y: number; nx: number; ny: number; tick: number; cargoState?: 'empty' | 'loading' | 'loaded' | 'unloading' }) {
  const g = useRef<THREE.Group>(null)
  const beacon = useRef<THREE.MeshBasicMaterial>(null)
  const lift = useRef<THREE.Group>(null)
  const cargo = useRef<THREE.Group>(null)
  const from = useRef(cell(x, y)); const to = useRef(cell(x, y)); const t0 = useRef(0)
  useEffect(() => { if (g.current) from.current.copy(g.current.position); to.current = cell(x, y); t0.current = performance.now() }, [x, y])
  useFrame(({ clock }, dt) => {
    if (!g.current) return
    const a = Math.min(1, (performance.now() - t0.current) / (tick * 900))
    g.current.position.lerpVectors(from.current, to.current, a * a * (3 - 2 * a))
    const d = cell(nx, ny).sub(to.current)
    if (d.lengthSq() > 0.01) {
      const want = Math.atan2(d.x, d.z)
      const delta = Math.atan2(Math.sin(want - g.current.rotation.y), Math.cos(want - g.current.rotation.y))
      g.current.rotation.y += delta * (1 - Math.exp(-8 * dt))
    }
    if (lift.current) {
      const targetLift = cargoState === 'loaded' ? 0.22 : cargoState === 'loading' ? 0.11 : 0.035
      lift.current.position.y = THREE.MathUtils.damp(lift.current.position.y, targetLift, 8, dt)
    }
    if (cargo.current) cargo.current.visible = cargoState !== 'empty'
    beacon.current?.color.set(Math.sin(clock.elapsedTime * 10) > 0 ? glow('#ffb648', 3) : new THREE.Color('#3a1a00'))
  })
  return (
    <>
      <group ref={g} position={cell(x, y)}>
        <RoundedBox args={[0.5, 0.34, 0.6]} radius={0.06} position-y={0.24} castShadow><meshStandardMaterial color="#f2a900" metalness={0.4} roughness={0.4} /></RoundedBox>
        <mesh position={[0, 0.56, -0.14]} castShadow><boxGeometry args={[0.42, 0.32, 0.3]} /><meshStandardMaterial color="#1b1f29" /></mesh>
        <mesh position={[0, 0.66, 0.32]} material={M.steel}><boxGeometry args={[0.06, 1.0, 0.05]} /></mesh>
        <group ref={lift}>
          {[-0.12, 0.12].map(dx => <mesh key={dx} position={[dx, 0.07, 0.5]} material={M.steel}><boxGeometry args={[0.06, 0.03, 0.42]} /></mesh>)}
          <group ref={cargo} position={[0, 0.25, 0.43]} visible={false}>
            <RoundedBox args={[0.34, 0.28, 0.34]} radius={0.035} position-y={0.14} castShadow>
              <meshStandardMaterial color="#bd8245" roughness={0.82} />
            </RoundedBox>
            <mesh position={[0, 0.285, 0.0]}>
              <boxGeometry args={[0.34, 0.025, 0.055]} />
              <meshStandardMaterial color="#e7c18a" roughness={0.72} />
            </mesh>
            <mesh position={[0, 0.14, 0.176]}>
              <boxGeometry args={[0.17, 0.12, 0.006]} />
              <meshBasicMaterial color="#87572d" />
            </mesh>
          </group>
        </group>
        {[-0.22, 0.22].flatMap(dx => [-0.18, 0.18].map(dz => <mesh key={`${dx}${dz}`} position={[dx, 0.08, dz]} rotation-z={Math.PI / 2}><cylinderGeometry args={[0.08, 0.08, 0.06, 14]} /><meshStandardMaterial color="#0b0d12" /></mesh>))}
        <mesh position={[0, 0.78, -0.14]}><sphereGeometry args={[0.055, 12, 12]} /><meshBasicMaterial ref={beacon} toneMapped={false} /></mesh>
      </group>
      {(nx !== x || ny !== y) && (
        <mesh position={cell(nx, ny, 0.014)} rotation-x={-Math.PI / 2}>
          <planeGeometry args={[0.9, 0.9]} /><meshBasicMaterial color="#ff4d70" transparent opacity={0.22} />
        </mesh>
      )}
    </>
  )
}

function Blocked({ x, y }: { x: number; y: number }) {
  return (
    <group position={cell(x, y)}>
      <mesh position-y={0.3}><boxGeometry args={[0.92, 0.6, 0.92]} /><meshBasicMaterial color="#ff4d70" transparent opacity={0.12} /></mesh>
      <mesh position-y={0.3}><boxGeometry args={[0.92, 0.6, 0.92]} /><meshBasicMaterial color={glow('#ff4d70', 1.6)} wireframe toneMapped={false} /></mesh>
      {[[-0.3, -0.3], [0.3, 0.3], [0.3, -0.3]].map(([dx, dz], i) => (
        <group key={i} position={[dx, 0, dz]}>
          <mesh position-y={0.17} castShadow><coneGeometry args={[0.09, 0.34, 16]} /><meshStandardMaterial color="#ff6a00" /></mesh>
          <mesh position-y={0.2}><cylinderGeometry args={[0.058, 0.07, 0.05, 16]} /><meshStandardMaterial color="#f5f5f5" /></mesh>
        </group>
      ))}
    </group>
  )
}

/* ================================================================ robots */
function RobotActor({ r, tick, selected, onSelect, showLabel, onPose }: {
  r: RobotView; tick: number; selected: boolean; onSelect: () => void; showLabel: boolean; onPose?: (v: THREE.Vector3) => void
}) {
  const g = useRef<THREE.Group>(null)
  const spin = useRef(0)
  const from = useRef(cell(r.x, r.y)); const to = useRef(cell(r.x, r.y)); const t0 = useRef(0)
  const burst = useRef<THREE.Mesh>(null); const burstT = useRef(-1e9)
  const lastDeliveries = useRef(r.deliveries); const lastStatus = useRef(r.status)
  const look = ROBOT_COLORS[r.id] ?? ROBOT_COLORS.robot_1

  // new confirmed snapshot → interpolate from the rendered pose to the confirmed cell, then stop
  useEffect(() => {
    if (g.current) from.current.copy(g.current.position)
    to.current = cell(r.x, r.y); t0.current = performance.now()
    if (from.current.distanceTo(to.current) > 2.5) from.current.copy(to.current) // reset / new episode: no sliding across the map
  }, [r.x, r.y])
  // success burst only after a confirmed delivery / completion
  useEffect(() => {
    if (r.deliveries > lastDeliveries.current || (r.status === 'finished' && lastStatus.current !== 'finished')) burstT.current = performance.now()
    lastDeliveries.current = r.deliveries; lastStatus.current = r.status
  }, [r.deliveries, r.status])

  useFrame((_, dt) => {
    if (!g.current) return
    const before = g.current.position.clone()
    const a = Math.min(1, (performance.now() - t0.current) / (tick * 900))
    g.current.position.lerpVectors(from.current, to.current, a * a * (3 - 2 * a))
    spin.current += before.distanceTo(g.current.position)
    const want = HEADING[r.heading] ?? 0
    g.current.rotation.y += Math.atan2(Math.sin(want - g.current.rotation.y), Math.cos(want - g.current.rotation.y)) * Math.min(1, dt * 9)
    if (selected) onPose?.(g.current.position)
    if (burst.current) {
      const p = (performance.now() - burstT.current) / 1100
      burst.current.visible = p >= 0 && p < 1
      burst.current.scale.setScalar(0.6 + p * 1.8)
      ;(burst.current.material as THREE.MeshBasicMaterial).opacity = Math.max(0, 1 - p)
    }
  })

  return (
    <group ref={g} position={cell(r.x, r.y)} onClick={e => { e.stopPropagation(); onSelect() }}
      onPointerOver={() => (document.body.style.cursor = 'pointer')} onPointerOut={() => (document.body.style.cursor = '')}>
      <group scale={1.45}>
        <RobotModel look={look} carrying={r.carrying} status={r.status} anim={r.anim} wheelSpin={spin} selected={selected} />
      </group>
      <pointLight color={look.main} intensity={2.2} distance={2} position-y={0.15} />
      <mesh ref={burst} rotation-x={-Math.PI / 2} position-y={0.03} visible={false}>
        <ringGeometry args={[0.5, 0.62, 48]} /><meshBasicMaterial color={glow('#28e8a1', 2.5)} transparent toneMapped={false} />
      </mesh>
      {showLabel && (
        <Html position={[0, 1.05, 0]} center distanceFactor={10} zIndexRange={[20, 0]}>
          <div onClick={onSelect} className="cursor-pointer select-none font-display text-[13px] font-bold px-2.5 py-0.5 rounded-lg whitespace-nowrap"
            style={{ color: '#fff', background: 'rgba(4,7,19,.82)', border: `1.5px solid ${look.main}`, boxShadow: `0 0 12px ${look.main}` }}>
            {look.label}{r.status === 'crashed' ? ' · CRASHED' : r.status === 'depleted' ? ' · BATTERY' : r.status === 'finished' ? ' ✓' : ''}
          </div>
        </Html>
      )}
    </group>
  )
}

/** Glowing confirmed movement history (only cells the backend actually reported). */
function Trail({ pts, color }: { pts: number[][]; color: string }) {
  if (pts.length < 2) return null
  return <Line points={pts.map(([x, y]) => cell(x, y, 0.03))} color={glow(color, 2.2)} lineWidth={4} transparent opacity={0.9} toneMapped={false} />
}

function TargetPin({ x, y, color, label }: { x: number; y: number; color: string; label: string }) {
  const g = useRef<THREE.Group>(null)
  useFrame(({ clock }) => { if (g.current) { g.current.position.y = 1.55 + Math.sin(clock.elapsedTime * 2.2) * 0.08; g.current.rotation.y = clock.elapsedTime } })
  return (
    <group position={cell(x, y)}>
      <group ref={g}>
        <mesh position-y={0.18}><sphereGeometry args={[0.2, 24, 16]} /><meshStandardMaterial color={color} emissive={color} emissiveIntensity={1.6} toneMapped={false} /></mesh>
        <mesh position-y={-0.08} rotation-x={Math.PI}><coneGeometry args={[0.17, 0.42, 24]} /><meshStandardMaterial color={color} emissive={color} emissiveIntensity={1.6} toneMapped={false} /></mesh>
        <mesh position={[0, 0.18, 0.15]}><sphereGeometry args={[0.075, 12, 12]} /><meshBasicMaterial color="#ffffff" /></mesh>
        <mesh position={[0, 0.18, -0.15]}><sphereGeometry args={[0.075, 12, 12]} /><meshBasicMaterial color="#ffffff" /></mesh>
      </group>
      <mesh rotation-x={-Math.PI / 2} position-y={0.02}><ringGeometry args={[0.2, 0.27, 32]} /><meshBasicMaterial color={glow(color, 2)} toneMapped={false} /></mesh>
      <mesh position-y={0.75}><cylinderGeometry args={[0.012, 0.012, 1.5, 6]} /><meshBasicMaterial color={color} transparent opacity={0.35} /></mesh>
      <Html position={[0, 2.15, 0]} center distanceFactor={10} style={{ pointerEvents: 'none' }}>
        <div className="font-display text-[11px] font-bold" style={{ color, textShadow: `0 0 8px ${color}` }}>{label}</div>
      </Html>
    </group>
  )
}

/* ================================================================ camera */
const VIEWS: Record<CamView, { pos: [number, number, number]; target: [number, number, number] }> = {
  cinematic: { pos: [0.5, 9.2, 18.5], target: [0, 0.45, 0.4] },
  hero: { pos: [-5.2, 5.5, 16.2], target: [2.5, 0.9, -1.2] },
  top: { pos: [0, 21.5, 0.01], target: [0, 0, 0] },
  focus: { pos: [0, 3.4, 4.8], target: [0, 0.3, 0] },
}

function CameraRig({ view, resetKey, zoomCmd, focus }: { view: CamView; resetKey: number; zoomCmd: { id: number; factor: number }; focus: THREE.Vector3 | null }) {
  const { camera } = useThree()
  const controls = useRef<any>(null)
  const goal = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null)
  const userActive = useRef(false)

  useEffect(() => {
    const v = VIEWS[view]
    goal.current = { pos: new THREE.Vector3(...v.pos), target: new THREE.Vector3(...v.target) }
    userActive.current = false
  }, [view, resetKey])

  useEffect(() => {
    if (!zoomCmd.id || !controls.current) return
    const t = (controls.current.target as THREE.Vector3).clone()
    goal.current = { pos: t.clone().add(camera.position.clone().sub(t).multiplyScalar(zoomCmd.factor)), target: t }
    userActive.current = false
  }, [zoomCmd, camera])

  useFrame((_, dt) => {
    const c = controls.current
    if (!c) return
    if (view === 'focus' && focus && !userActive.current) {
      const target = focus.clone().setY(0.3)
      goal.current = { pos: target.clone().add(new THREE.Vector3(1.8, 3.0, 3.6)), target }
    }
    if (goal.current && !userActive.current) {
      const k = Math.min(1, dt * 3)
      camera.position.lerp(goal.current.pos, k)
      c.target.lerp(goal.current.target, k)
      if (view !== 'focus' && camera.position.distanceTo(goal.current.pos) < 0.02) goal.current = null
    }
    c.update()
  })
  // Manual orbit/pan/zoom remains enabled in every 3D view. A user gesture takes
  // ownership from the automatic view/focus rig until the next explicit view reset.
  return <OrbitControls ref={controls} makeDefault
    enableRotate enablePan enableZoom screenSpacePanning
    enableDamping dampingFactor={0.085}
    rotateSpeed={0.72} panSpeed={0.78} zoomSpeed={0.88}
    minPolarAngle={0.12} maxPolarAngle={Math.PI / 2.03}
    minDistance={3} maxDistance={36}
    onStart={() => { userActive.current = true; goal.current = null }} />
}

/* ================================================================ public component */
function FirstFrame({ onReady }: { onReady?: () => void }) {
  const done = useRef(false)
  useFrame(() => { if (!done.current) { done.current = true; onReady?.() } })
  return null
}

export function Warehouse3D({ layout, snapshot, trails, speed, view, resetKey, zoomCmd, selected, onSelect, showLabels = true, bloom = true, onReady }: {
  layout: Layout; snapshot: Snapshot | null; trails: Record<string, number[][]>; speed: number; view: CamView; resetKey: number
  zoomCmd: { id: number; factor: number }; selected: string; onSelect: (id: string) => void; showLabels?: boolean; bloom?: boolean; onReady?: () => void
}) {
  const tick = 1 / Math.max(0.25, speed)
  const chargers = snapshot?.chargers ?? layout.chargers.map(c => ({ ...c, online: true }))
  const focus = useRef(new THREE.Vector3())
  const hasFocus = !!snapshot?.robots.some(r => r.id === selected)
  const v = VIEWS[view]
  return (
    <Canvas shadows dpr={[1, 1.5]} camera={{ fov: 47, position: v.pos, near: 0.1, far: 90 }} gl={{ antialias: true, powerPreference: 'high-performance' }}
      onCreated={({ gl }) => { gl.toneMapping = THREE.ACESFilmicToneMapping; gl.toneMappingExposure = 1.05 }}>
      <color attach="background" args={['#050a18']} />
      <fog attach="fog" args={['#070e24', 22, 52]} />
      <ambientLight intensity={0.28} />
      <hemisphereLight args={['#8fb4ff', '#0a0f22', 0.55]} />
      <directionalLight position={[5, 11, 7]} intensity={1.15} castShadow shadow-mapSize={[1024, 1024]}
        shadow-camera-left={-12} shadow-camera-right={12} shadow-camera-top={12} shadow-camera-bottom={-12} />
      <pointLight position={[-7, 3.5, -5]} color="#3478ff" intensity={40} distance={16} />
      <pointLight position={[7, 3.5, 5]} color="#9560ff" intensity={30} distance={16} />
      <CameraRig view={view} resetKey={resetKey} zoomCmd={zoomCmd} focus={hasFocus ? focus.current : null} />
      <Suspense fallback={null}>
       <LabelsCtx.Provider value={showLabels}>
        <Floor layout={layout} />
        <Building showCeiling={view !== 'top'} />
        <Racks shelves={layout.shelves} />
        {layout.pickups.map(p => <PickupStation key={p.id} {...p} />)}
        {layout.deliveries.map(d => <DeliveryStation key={d.id} {...d} />)}
        {chargers.map(c => <ChargerTower key={c.id} {...c} />)}
        {snapshot?.blocked.map(([x, y]) => <Blocked key={`${x}-${y}`} x={x} y={y} />)}
        {snapshot?.obstacles.map(o => <Forklift key={o.id} x={o.x} y={o.y} nx={o.next_x} ny={o.next_y} tick={tick} cargoState={o.cargo_state} />)}
        {snapshot?.robots.map(r => {
          const col = (ROBOT_COLORS[r.id] ?? ROBOT_COLORS.robot_1).main
          return (
            <group key={r.id}>
              <Trail pts={trails[r.id] ?? []} color={col} />
              {r.target && r.status === 'active' && <TargetPin x={r.target.x} y={r.target.y} color={col} label={r.target.name} />}
              <RobotActor r={r} tick={tick} selected={selected === r.id} onSelect={() => onSelect(r.id)} showLabel={showLabels}
                onPose={p => focus.current.copy(p)} />
            </group>
          )
        })}
       </LabelsCtx.Provider>
        <FirstFrame onReady={onReady} />
      </Suspense>
      {bloom && (
        <EffectComposer multisampling={0}>
          <Bloom mipmapBlur intensity={0.85} luminanceThreshold={1} luminanceSmoothing={0.2} />
        </EffectComposer>
      )}
    </Canvas>
  )
}

/** Small turntable of the shared robot model, used by the Robot Inspector. */
export function RobotThumb({ id, carrying = false, status = 'active', anim = 'idle' }: { id: string; carrying?: boolean; status?: string; anim?: string }) {
  const look = ROBOT_COLORS[id] ?? ROBOT_COLORS.robot_1
  return (
    <Canvas dpr={[1, 1.5]} camera={{ fov: 30, position: [1.5, 1.05, 1.9] }} gl={{ alpha: true, antialias: true }}
      onCreated={({ camera }) => camera.lookAt(0, 0.22, 0)}>
      <ambientLight intensity={0.5} />
      <directionalLight position={[2, 3, 2]} intensity={1.6} />
      <pointLight position={[-1.5, 1, 1]} color={look.main} intensity={4} distance={4} />
      <Turntable><RobotModel look={look} carrying={carrying} status={status} anim={anim} selected /></Turntable>
      <mesh rotation-x={-Math.PI / 2}><circleGeometry args={[0.85, 48]} /><meshBasicMaterial color="#0b1530" transparent opacity={0.85} /></mesh>
    </Canvas>
  )
}
function Turntable({ children }: { children: React.ReactNode }) {
  const g = useRef<THREE.Group>(null)
  useFrame((_, dt) => { if (g.current) g.current.rotation.y += dt * 0.5 })
  return <group ref={g}>{children}</group>
}
