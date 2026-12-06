import { RoundedBox } from '@react-three/drei'
import { useFrame } from '@react-three/fiber'
import { useMemo, useRef, type MutableRefObject } from 'react'
import * as THREE from 'three'

/**
 * Shared autonomous mobile robot (AMR) model — target: 06_robot_model_visual.png.
 * Low wide chassis, white/silver upper shell, dark lower body, four wheels in housings with lit hubs,
 * dark front grille with two light bars, LiDAR puck, status beacon and a loading deck.
 * Front faces +Z. Size ≈ 0.62 × 0.36 × 0.80 (one grid cell = 1 unit).
 */
export type RobotLook = { main: string; glow: string }

const shell = new THREE.MeshStandardMaterial({ color: '#e8edf5', metalness: 0.55, roughness: 0.22 })
const shellDead = new THREE.MeshStandardMaterial({ color: '#4a505c', metalness: 0.4, roughness: 0.6 })
const dark = new THREE.MeshStandardMaterial({ color: '#141b2b', metalness: 0.7, roughness: 0.35 })
const tire = new THREE.MeshStandardMaterial({ color: '#0b0d12', roughness: 0.85 })
const cardboard = new THREE.MeshStandardMaterial({ color: '#c79b62', roughness: 0.9 })
const tape = new THREE.MeshStandardMaterial({ color: '#8d6a3d', roughness: 0.8 })
const wheelGeo = new THREE.CylinderGeometry(0.105, 0.105, 0.08, 24)
const hubGeo = new THREE.TorusGeometry(0.065, 0.014, 8, 24)

function glowMat(color: string, intensity = 2.2) {
  return new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), toneMapped: false })
}

export function RobotModel({ look, carrying, status = 'active', anim = 'idle', wheelSpin, selected = false, showRing = true }: {
  look: RobotLook; carrying: boolean; status?: string; anim?: string
  wheelSpin?: MutableRefObject<number>; selected?: boolean; showRing?: boolean
}) {
  const body = useRef<THREE.Group>(null)
  const wheels = useRef<THREE.Group>(null)
  const lidar = useRef<THREE.Mesh>(null)
  const beacon = useRef<THREE.MeshBasicMaterial>(null)
  const pkg = useRef<THREE.Group>(null)
  const chargeA = useRef<THREE.Mesh>(null)
  const chargeB = useRef<THREE.Mesh>(null)
  const ring = useRef<THREE.MeshBasicMaterial>(null)
  const pkgY = useRef(carrying ? 0 : 0.6)

  const dead = status === 'crashed' || status === 'depleted'
  const mats = useMemo(() => ({
    strip: glowMat(look.main, 2.6), head: glowMat(look.main, 3), hub: glowMat(look.main, 2.4),
    rear: glowMat(look.glow, 1.8), ring: new THREE.MeshBasicMaterial({ color: new THREE.Color(look.main).multiplyScalar(1.6), transparent: true, opacity: 0.6, toneMapped: false }),
  }), [look.main, look.glow])
  const charging = anim === 'charging'

  useFrame(({ clock }, dt) => {
    const t = clock.elapsedTime
    if (body.current) {
      // idle "breathing": a few millimetres of suspension travel; tilt when crashed
      body.current.position.y = dead ? 0 : Math.sin(t * 2.2) * 0.004
      body.current.rotation.z = THREE.MathUtils.lerp(body.current.rotation.z, status === 'crashed' ? 0.22 : 0, Math.min(1, dt * 4))
    }
    if (wheels.current && wheelSpin) wheels.current.children.forEach(w => { w.rotation.x = wheelSpin.current / 0.105 })
    if (lidar.current && !dead) lidar.current.rotation.y = t * 5
    if (beacon.current) {
      const c = status === 'crashed' ? '#ff4d70' : status === 'depleted' ? '#ffb648' : status === 'finished' ? '#28e8a1' : charging ? '#28e8a1' : look.main
      const k = dead ? (Math.sin(t * 9) > 0 ? 3 : 0.3) : 1.6 + Math.sin(t * 2.5) * 0.8
      beacon.current.color.set(c).multiplyScalar(k)
    }
    // pickup: the package drops onto the deck only once the backend says carrying=true; delivery lifts it away
    const want = carrying ? 0 : 0.6
    pkgY.current = THREE.MathUtils.lerp(pkgY.current, want, Math.min(1, dt * 6))
    if (pkg.current) {
      pkg.current.position.y = 0.36 + pkgY.current
      pkg.current.visible = pkgY.current < 0.55
      pkg.current.scale.setScalar(1 - pkgY.current * 0.8)
    }
    for (const [m, off] of [[chargeA.current, 0], [chargeB.current, 0.5]] as const) {
      if (!m) continue
      const p = (t * 0.9 + off) % 1
      m.position.y = 0.05 + p * 0.85
      m.scale.setScalar(1 - p * 0.35)
      ;(m.material as THREE.MeshBasicMaterial).opacity = charging ? 0.9 * (1 - p) : 0
    }
    if (ring.current) ring.current.opacity = (selected ? 0.95 : 0.55) + Math.sin(t * 3) * 0.08
  })

  return (
    <group>
      <group ref={body}>
        {/* lower dark body */}
        <RoundedBox args={[0.6, 0.15, 0.78]} radius={0.05} position-y={0.15} material={dark} castShadow />
        {/* white upper shell, slightly tapered look via two stacked boxes */}
        <RoundedBox args={[0.62, 0.11, 0.8]} radius={0.05} position-y={0.255} material={dead ? shellDead : shell} castShadow />
        <RoundedBox args={[0.5, 0.04, 0.62]} radius={0.02} position-y={0.322} material={dark} />
        {/* glowing side/edge strip */}
        <mesh position-y={0.205} material={dead ? glowMat('#ff4d70', 1.2) : mats.strip}><boxGeometry args={[0.625, 0.018, 0.805]} /></mesh>
        {/* front: grille + two light bars */}
        <mesh position={[0, 0.2, 0.401]} material={dark}><boxGeometry args={[0.36, 0.11, 0.01]} /></mesh>
        {[-0.1, -0.05, 0, 0.05, 0.1].map(x => <mesh key={x} position={[x, 0.2, 0.407]}><boxGeometry args={[0.012, 0.08, 0.004]} /><meshStandardMaterial color="#2a3550" /></mesh>)}
        {[-0.235, 0.235].map(x => <mesh key={x} position={[x, 0.21, 0.403]} material={mats.head}><boxGeometry args={[0.11, 0.05, 0.01]} /></mesh>)}
        {/* rear lights */}
        {[-0.21, 0.21].map(x => <mesh key={x} position={[x, 0.21, -0.403]} material={mats.rear}><boxGeometry args={[0.12, 0.035, 0.01]} /></mesh>)}
        {/* wheel housings */}
        {[[-0.3, 0.25], [0.3, 0.25], [-0.3, -0.25], [0.3, -0.25]].map(([x, z], i) => (
          <RoundedBox key={i} args={[0.08, 0.17, 0.27]} radius={0.03} position={[x, 0.13, z]} material={dark} />
        ))}
        {/* LiDAR + status beacon */}
        <mesh position={[0, 0.37, 0.24]} material={dark}><cylinderGeometry args={[0.055, 0.065, 0.06, 20]} /></mesh>
        <mesh ref={lidar} position={[0, 0.405, 0.24]} material={mats.hub}><cylinderGeometry args={[0.045, 0.045, 0.02, 6]} /></mesh>
        <mesh position={[0.2, 0.36, -0.27]}><sphereGeometry args={[0.03, 12, 12]} /><meshBasicMaterial ref={beacon} toneMapped={false} /></mesh>
        {/* package (two cartons) — shown only while backend reports carrying */}
        <group ref={pkg} position-y={0.96}>
          <mesh position={[-0.08, 0.12, 0.04]} material={cardboard} castShadow><boxGeometry args={[0.3, 0.24, 0.42]} /></mesh>
          <mesh position={[-0.08, 0.241, 0.04]} material={tape}><boxGeometry args={[0.06, 0.004, 0.42]} /></mesh>
          <mesh position={[0.15, 0.09, -0.06]} material={cardboard} castShadow><boxGeometry args={[0.2, 0.18, 0.26]} /></mesh>
        </group>
      </group>
      {/* wheels (outside body group so they stay on the floor) */}
      <group ref={wheels}>
        {[[-0.335, 0.25], [0.335, 0.25], [-0.335, -0.25], [0.335, -0.25]].map(([x, z], i) => (
          <group key={i} position={[x, 0.105, z]}>
            <mesh rotation-z={Math.PI / 2} geometry={wheelGeo} material={tire} />
            <mesh rotation-y={Math.PI / 2} position-x={x > 0 ? 0.041 : -0.041} geometry={hubGeo} material={mats.hub} />
          </group>
        ))}
      </group>
      {/* floor ring */}
      {showRing && (
        <mesh rotation-x={-Math.PI / 2} position-y={0.012}>
          <ringGeometry args={[0.56, selected ? 0.66 : 0.62, 48]} />
          <meshBasicMaterial ref={ring} color={new THREE.Color(look.main).multiplyScalar(1.6)} transparent opacity={0.6} toneMapped={false} />
        </mesh>
      )}
      {/* charging energy rings */}
      <mesh ref={chargeA} rotation-x={-Math.PI / 2}><ringGeometry args={[0.46, 0.5, 40]} /><meshBasicMaterial color={new THREE.Color('#28e8a1').multiplyScalar(2)} transparent opacity={0} toneMapped={false} /></mesh>
      <mesh ref={chargeB} rotation-x={-Math.PI / 2}><ringGeometry args={[0.46, 0.5, 40]} /><meshBasicMaterial color={new THREE.Color('#28e8a1').multiplyScalar(2)} transparent opacity={0} toneMapped={false} /></mesh>
    </group>
  )
}
