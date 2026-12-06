import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Html, Instance, Instances, Line, MeshReflectorMaterial, OrbitControls, RoundedBox, Sparkles } from '@react-three/drei'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import type { Layout, RobotView, Snapshot } from '../../api/client'
import { ROBOT_COLORS } from '../../stores/sim'

const cell = (x: number, y: number, h = 0) => new THREE.Vector3(x - 5.5, h, y - 5.5)
const STATUS_COLOR: Record<string, string> = {
  active: '#29e6a0', finished: '#19e5ff', crashed: '#ff496f', depleted: '#ffb84d', timeout: '#9b5cff',
}

/* ---------------------------------------------------------------- floor */
function Floor() {
  const grid = useMemo(() => {
    const pts: number[] = []
    for (let i = 0; i <= 12; i++) {
      pts.push(i - 6, 0.004, -6, i - 6, 0.004, 6, -6, 0.004, i - 6, 6, 0.004, i - 6)
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
    return g
  }, [])
  return (
    <group>
      <mesh rotation-x={-Math.PI / 2} position-y={-0.01} receiveShadow>
        <planeGeometry args={[40, 40]} />
        <MeshReflectorMaterial blur={[300, 80]} resolution={1024} mixBlur={1} mixStrength={18} roughness={0.85}
          depthScale={1} minDepthThreshold={0.4} maxDepthThreshold={1.2} color="#0a1024" metalness={0.6} mirror={0.5} />
      </mesh>
      <lineSegments geometry={grid}>
        <lineBasicMaterial color="#1f5fff" transparent opacity={0.28} />
      </lineSegments>
      {/* yellow / black safety border */}
      {[[0, -6.08, 12.3, 0.08], [0, 6.08, 12.3, 0.08], [-6.08, 0, 0.08, 12.3], [6.08, 0, 0.08, 12.3]].map(([x, z, w, d], i) => (
        <mesh key={i} position={[x, 0.006, z]} rotation-x={-Math.PI / 2}>
          <planeGeometry args={[w, d]} />
          <meshBasicMaterial color="#ffc400" />
        </mesh>
      ))}
    </group>
  )
}

/* ---------------------------------------------------------------- racks */
const BOX_COLORS = ['#b9864f', '#c99a5e', '#a8743f', '#d2a86b']
function Racks({ shelves }: { shelves: number[][] }) {
  const boxes = useMemo(() => {
    const out: { p: [number, number, number]; s: number; c: string }[] = []
    shelves.forEach(([x, y], i) => {
      ;[0.18, 0.66].forEach((h, j) => {
        for (let k = 0; k < 2; k++) {
          if ((i * 7 + j * 3 + k) % 5 === 0) continue
          const v = cell(x, y, h + 0.17)
          out.push({ p: [v.x + (k ? 0.2 : -0.2), v.y, v.z + (((i + j + k) % 3) - 1) * 0.08], s: 0.28 + ((i + k) % 3) * 0.03, c: BOX_COLORS[(i + j + k) % 4] })
        }
      })
    })
    return out
  }, [shelves])
  return (
    <group>
      <Instances limit={shelves.length * 4} castShadow>
        <boxGeometry args={[0.05, 1.15, 0.05]} />
        <meshStandardMaterial color="#2f63d8" metalness={0.7} roughness={0.35} emissive="#1030a0" emissiveIntensity={0.25} />
        {shelves.flatMap(([x, y]) => [[-0.42, -0.42], [0.42, -0.42], [-0.42, 0.42], [0.42, 0.42]].map(([dx, dz], j) => {
          const v = cell(x, y, 0.575)
          return <Instance key={`${x}-${y}-${j}`} position={[v.x + dx, v.y, v.z + dz]} />
        }))}
      </Instances>
      <Instances limit={shelves.length * 2} receiveShadow castShadow>
        <boxGeometry args={[0.9, 0.04, 0.9]} />
        <meshStandardMaterial color="#ff7a1a" metalness={0.5} roughness={0.5} emissive="#8a2d00" emissiveIntensity={0.25} />
        {shelves.flatMap(([x, y]) => [0.16, 0.64, 1.12].slice(0, 2).map((h, j) => {
          const v = cell(x, y, h)
          return <Instance key={`${x}-${y}-p${j}`} position={[v.x, v.y, v.z]} />
        }))}
      </Instances>
      <Instances limit={boxes.length} castShadow>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial roughness={0.85} />
        {boxes.map((b, i) => <Instance key={i} position={b.p} scale={b.s} color={b.c} />)}
      </Instances>
    </group>
  )
}

/* ---------------------------------------------------------------- stations */
function Pad({ x, y, color, label, offline }: { x: number; y: number; color: string; label: string; offline?: boolean }) {
  const ring = useRef<THREE.Mesh>(null)
  useFrame(({ clock }) => {
    if (ring.current) ring.current.rotation.z = clock.elapsedTime * 0.8
  })
  const c = offline ? '#ff496f' : color
  return (
    <group position={cell(x, y)}>
      <mesh rotation-x={-Math.PI / 2} position-y={0.012}>
        <planeGeometry args={[0.86, 0.86]} />
        <meshBasicMaterial color={c} transparent opacity={0.22} />
      </mesh>
      <mesh ref={ring} rotation-x={-Math.PI / 2} position-y={0.02}>
        <ringGeometry args={[0.32, 0.4, 6]} />
        <meshBasicMaterial color={c} toneMapped={false} />
      </mesh>
      <Html position={[0, 0.5, 0]} center distanceFactor={9} zIndexRange={[10, 0]}>
        <div className="font-display text-[11px] font-bold px-1.5 rounded" style={{ color: c, background: 'rgba(5,8,22,.75)', border: `1px solid ${c}` }}>{label}</div>
      </Html>
    </group>
  )
}

function Charger({ x, y, online, id }: { x: number; y: number; online: boolean; id: string }) {
  const c = online ? '#29e6a0' : '#ff496f'
  return (
    <>
    <Pad x={x} y={y} color={c} label={id} offline={!online} />
    <group position={cell(x, y)}>
      <group position={[0.3, 0, y === 0 ? -0.3 : 0.3]}>
        <RoundedBox args={[0.32, 1.1, 0.3]} radius={0.05} position-y={0.55} castShadow>
          <meshStandardMaterial color="#d9e3f0" metalness={0.6} roughness={0.3} />
        </RoundedBox>
        <mesh position={[0, 0.65, y === 0 ? 0.16 : -0.16]}>
          <boxGeometry args={[0.2, 0.55, 0.02]} />
          <meshBasicMaterial color={c} toneMapped={false} />
        </mesh>
        <pointLight color={c} intensity={2} distance={2.2} position-y={0.8} />
      </group>
    </group>
    </>
  )
}

/* ---------------------------------------------------------------- forklift (moving obstacle) */
function Forklift({ x, y, nx, ny, speed }: { x: number; y: number; nx: number; ny: number; speed: number }) {
  const g = useRef<THREE.Group>(null)
  const beacon = useRef<THREE.MeshBasicMaterial>(null)
  const target = cell(x, y)
  useFrame(({ clock }, dt) => {
    if (!g.current) return
    g.current.position.lerp(target, 1 - Math.exp(-dt * speed * 3))
    const d = cell(nx, ny).sub(target)
    if (d.lengthSq() > 0.01) {
      const want = Math.atan2(d.x, d.z)
      g.current.rotation.y += Math.atan2(Math.sin(want - g.current.rotation.y), Math.cos(want - g.current.rotation.y)) * Math.min(1, dt * 6)
    }
    if (beacon.current) beacon.current.color.set(Math.sin(clock.elapsedTime * 10) > 0 ? '#ffb84d' : '#5a2a00')
  })
  return (
    <>
      <group ref={g} position={target}>
        <RoundedBox args={[0.5, 0.35, 0.62]} radius={0.06} position-y={0.25} castShadow>
          <meshStandardMaterial color="#ffb000" metalness={0.4} roughness={0.4} />
        </RoundedBox>
        <mesh position={[0, 0.55, -0.15]} castShadow><boxGeometry args={[0.42, 0.3, 0.3]} /><meshStandardMaterial color="#222" /></mesh>
        <mesh position={[0, 0.6, 0.33]}><boxGeometry args={[0.05, 0.9, 0.05]} /><meshStandardMaterial color="#444" /></mesh>
        <mesh position={[0.12, 0.08, 0.5]}><boxGeometry args={[0.06, 0.03, 0.4]} /><meshStandardMaterial color="#888" metalness={0.8} /></mesh>
        <mesh position={[-0.12, 0.08, 0.5]}><boxGeometry args={[0.06, 0.03, 0.4]} /><meshStandardMaterial color="#888" metalness={0.8} /></mesh>
        <mesh position={[0, 0.78, -0.15]}><sphereGeometry args={[0.06, 12, 12]} /><meshBasicMaterial ref={beacon} toneMapped={false} /></mesh>
        <Html position={[0, 1.05, 0]} center distanceFactor={9} zIndexRange={[10, 0]}>
          <div className="text-[10px] font-bold text-amber font-display">⚠ FORKLIFT</div>
        </Html>
      </group>
      {(nx !== x || ny !== y) && (
        <mesh position={cell(nx, ny, 0.015)} rotation-x={-Math.PI / 2}>
          <planeGeometry args={[0.9, 0.9]} />
          <meshBasicMaterial color="#ff496f" transparent opacity={0.28} />
        </mesh>
      )}
    </>
  )
}

function Blocked({ x, y }: { x: number; y: number }) {
  return (
    <group position={cell(x, y)}>
      <mesh position-y={0.35}><boxGeometry args={[0.9, 0.7, 0.9]} /><meshBasicMaterial color="#ff496f" transparent opacity={0.18} /></mesh>
      <mesh position-y={0.35}><boxGeometry args={[0.9, 0.7, 0.9]} /><meshBasicMaterial color="#ff496f" wireframe /></mesh>
      {[[-0.28, -0.28], [0.28, 0.28]].map(([dx, dz], i) => (
        <mesh key={i} position={[dx, 0.17, dz]} castShadow><coneGeometry args={[0.1, 0.34, 16]} /><meshStandardMaterial color="#ff6a00" /></mesh>
      ))}
    </group>
  )
}

/* ---------------------------------------------------------------- AMR robot */
function Robot({ r, speed, selected, onSelect }: { r: RobotView; speed: number; selected: boolean; onSelect: () => void }) {
  const g = useRef<THREE.Group>(null)
  const wheels = useRef<THREE.Group>(null)
  const lidar = useRef<THREE.Mesh>(null)
  const chargeRing = useRef<THREE.Mesh>(null)
  const col = ROBOT_COLORS[r.id]
  const target = cell(r.x, r.y)
  const heading = { UP: Math.PI, DOWN: 0, LEFT: -Math.PI / 2, RIGHT: Math.PI / 2 }[r.heading] ?? 0
  const dead = r.status === 'crashed' || r.status === 'depleted'
  useFrame(({ clock }, dt) => {
    if (!g.current) return
    const before = g.current.position.clone()
    g.current.position.lerp(target, 1 - Math.exp(-dt * speed * 3))
    const moved = before.distanceTo(g.current.position)
    const dr = Math.atan2(Math.sin(heading - g.current.rotation.y), Math.cos(heading - g.current.rotation.y))
    g.current.rotation.y += dr * Math.min(1, dt * 8)
    g.current.rotation.z = THREE.MathUtils.lerp(g.current.rotation.z, dead ? 0.35 : 0, dt * 4)
    wheels.current?.children.forEach(w => { w.rotation.x += moved * 9 })
    if (lidar.current) lidar.current.rotation.y = clock.elapsedTime * 4
    if (chargeRing.current) {
      const t = (clock.elapsedTime * 0.8) % 1
      chargeRing.current.position.y = 0.05 + t * 0.9
      ;(chargeRing.current.material as THREE.MeshBasicMaterial).opacity = r.anim === 'charging' ? 0.8 * (1 - t) : 0
    }
  })
  const statusColor = STATUS_COLOR[r.status] ?? '#29e6a0'
  return (
    <group ref={g} position={target} scale={1.3} onClick={e => { e.stopPropagation(); onSelect() }}>
      {/* chassis */}
      <RoundedBox args={[0.66, 0.2, 0.72]} radius={0.07} position-y={0.17} castShadow>
        <meshStandardMaterial color={dead ? '#3a3f4a' : '#e9eef6'} metalness={0.55} roughness={0.25} />
      </RoundedBox>
      <RoundedBox args={[0.6, 0.06, 0.66]} radius={0.03} position-y={0.29}>
        <meshStandardMaterial color="#121a2e" metalness={0.6} roughness={0.4} />
      </RoundedBox>
      {/* neon light strip */}
      <mesh position-y={0.12}>
        <boxGeometry args={[0.68, 0.03, 0.74]} />
        <meshBasicMaterial color={dead ? '#ff496f' : col.main} toneMapped={false} />
      </mesh>
      {/* front lights */}
      {[-0.17, 0.17].map(dx => (
        <mesh key={dx} position={[dx, 0.19, 0.365]}><boxGeometry args={[0.1, 0.04, 0.01]} /><meshBasicMaterial color="#d8f7ff" toneMapped={false} /></mesh>
      ))}
      {/* wheels */}
      <group ref={wheels}>
        {[[-0.3, 0.24], [0.3, 0.24], [-0.3, -0.24], [0.3, -0.24]].map(([dx, dz], i) => (
          <mesh key={i} position={[dx, 0.08, dz]} rotation-z={Math.PI / 2}>
            <cylinderGeometry args={[0.08, 0.08, 0.06, 16]} /><meshStandardMaterial color="#1a1a1a" />
          </mesh>
        ))}
      </group>
      {/* lidar */}
      <mesh position={[0, 0.36, 0.2]}><cylinderGeometry args={[0.06, 0.07, 0.08, 20]} /><meshStandardMaterial color="#222b40" metalness={0.7} /></mesh>
      <mesh ref={lidar} position={[0, 0.41, 0.2]}><cylinderGeometry args={[0.05, 0.05, 0.03, 6]} /><meshBasicMaterial color={col.main} toneMapped={false} /></mesh>
      {/* status light */}
      <mesh position={[0.22, 0.34, -0.25]}><sphereGeometry args={[0.035, 12, 12]} /><meshBasicMaterial color={statusColor} toneMapped={false} /></mesh>
      {/* carried package */}
      {r.carrying && (
        <group position-y={0.47}>
          <mesh castShadow><boxGeometry args={[0.36, 0.3, 0.36]} /><meshStandardMaterial color="#c99a5e" roughness={0.8} /></mesh>
          <mesh position-y={0.151}><boxGeometry args={[0.37, 0.005, 0.08]} /><meshStandardMaterial color="#8a6a3c" /></mesh>
        </group>
      )}
      {/* underglow + selection ring */}
      <mesh rotation-x={-Math.PI / 2} position-y={0.01}>
        <ringGeometry args={[0.42, selected ? 0.52 : 0.47, 40]} />
        <meshBasicMaterial color={col.main} transparent opacity={selected ? 0.95 : 0.45} toneMapped={false} />
      </mesh>
      <pointLight color={col.main} intensity={1.6} distance={1.6} position-y={0.1} />
      <mesh ref={chargeRing} rotation-x={-Math.PI / 2}>
        <ringGeometry args={[0.4, 0.46, 32]} /><meshBasicMaterial color="#29e6a0" transparent opacity={0} toneMapped={false} />
      </mesh>
      <Html position={[0, 0.95, 0]} center distanceFactor={8} zIndexRange={[20, 0]}>
        <div onClick={onSelect} className="cursor-pointer select-none font-display text-[13px] font-bold px-2.5 py-0.5 rounded-lg whitespace-nowrap"
          style={{ color: '#fff', background: 'rgba(8,14,34,.85)', border: `1.5px solid ${col.main}`, boxShadow: `0 0 12px ${col.main}` }}>
          {col.label}{dead ? ' ✖' : r.status === 'finished' ? ' ✔' : ''}
        </div>
      </Html>
    </group>
  )
}

function Route({ r }: { r: RobotView }) {
  const col = ROBOT_COLORS[r.id]
  if (r.path.length < 2) return null
  const pts = r.path.map(([x, y]) => cell(x, y, 0.03))
  return <Line points={pts} color={col.main} lineWidth={3.5} transparent opacity={0.85} toneMapped={false} />
}

function TargetHolo({ x, y, color }: { x: number; y: number; color: string }) {
  const cube = useRef<THREE.Mesh>(null)
  useFrame(({ clock }) => {
    if (cube.current) {
      cube.current.rotation.y = clock.elapsedTime * 1.2
      cube.current.position.y = 0.85 + Math.sin(clock.elapsedTime * 2) * 0.06
    }
  })
  return (
    <group position={cell(x, y)}>
      <mesh position-y={0.4}>
        <cylinderGeometry args={[0.36, 0.42, 0.8, 32, 1, true]} />
        <meshBasicMaterial color={color} transparent opacity={0.13} side={THREE.DoubleSide} toneMapped={false} />
      </mesh>
      <mesh ref={cube}>
        <boxGeometry args={[0.22, 0.22, 0.22]} />
        <meshStandardMaterial color="#ffd27a" emissive={color} emissiveIntensity={0.6} />
      </mesh>
    </group>
  )
}

/* ---------------------------------------------------------------- camera */
function CameraRig({ mode, resetKey }: { mode: '3d' | 'top'; resetKey: number }) {
  const { camera } = useThree()
  const controls = useRef<any>(null)
  useEffect(() => {
    if (mode === 'top') camera.position.set(0, 15.5, 0.01)
    else camera.position.set(-1, 8.2, 9)
    controls.current?.target.set(0, 0, 0.3)
    controls.current?.update()
  }, [mode, resetKey, camera])
  return <OrbitControls ref={controls} makeDefault enableDamping maxPolarAngle={Math.PI / 2.15} minDistance={4} maxDistance={26} />
}

export function Warehouse3D({ layout, snapshot, speed, mode, resetKey, selected, onSelect, zoom }: {
  layout: Layout; snapshot: Snapshot | null; speed: number; mode: '3d' | 'top'; resetKey: number;
  selected: string; onSelect: (id: string) => void; zoom: number
}) {
  const chargers = snapshot?.chargers ?? layout.chargers.map(c => ({ ...c, online: true }))
  return (
    <Canvas shadows dpr={[1, 1.75]} camera={{ fov: 42, position: [-1, 8.2, 9], zoom }} gl={{ antialias: true }}>
      <color attach="background" args={['#050816']} />
      <fog attach="fog" args={['#050816', 16, 34]} />
      <ambientLight intensity={0.35} />
      <hemisphereLight args={['#7fb2ff', '#0a0f22', 0.5]} />
      <directionalLight position={[6, 12, 6]} intensity={1.3} castShadow shadow-mapSize={[2048, 2048]}
        shadow-camera-left={-9} shadow-camera-right={9} shadow-camera-top={9} shadow-camera-bottom={-9} />
      <pointLight position={[-6, 4, -6]} color="#3478ff" intensity={30} distance={18} />
      <pointLight position={[6, 4, 6]} color="#9b5cff" intensity={30} distance={18} />
      <CameraRig mode={mode} resetKey={resetKey} />
      <Floor />
      <Racks shelves={layout.shelves} />
      {layout.pickups.map(p => <Pad key={p.id} x={p.x} y={p.y} color="#19e5ff" label={p.id} />)}
      {layout.deliveries.map(d => <Pad key={d.id} x={d.x} y={d.y} color="#ffb84d" label={d.id} />)}
      {chargers.map(c => <Charger key={c.id} {...c} />)}
      {snapshot?.blocked.map(([x, y]) => <Blocked key={`${x}-${y}`} x={x} y={y} />)}
      {snapshot?.obstacles.map(o => <Forklift key={o.id} x={o.x} y={o.y} nx={o.next_x} ny={o.next_y} speed={speed} />)}
      {snapshot?.robots.map(r => (
        <group key={r.id}>
          <Route r={r} />
          {r.target && r.status === 'active' && <TargetHolo x={r.target.x} y={r.target.y} color={ROBOT_COLORS[r.id].main} />}
          <Robot r={r} speed={speed} selected={selected === r.id} onSelect={() => onSelect(r.id)} />
        </group>
      ))}
      <Sparkles count={60} scale={[14, 4, 14]} position-y={2} size={2} speed={0.3} color="#19e5ff" opacity={0.5} />
    </Canvas>
  )
}
