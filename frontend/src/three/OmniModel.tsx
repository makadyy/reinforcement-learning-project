import { Canvas, useFrame } from '@react-three/fiber'
import { RoundedBox } from '@react-three/drei'
import { Bloom, EffectComposer } from '@react-three/postprocessing'
import { useMemo, useRef, type MutableRefObject } from 'react'
import * as THREE from 'three'
import type { OmniState } from '../stores/omni'

/**
 * OMNI — articulated 3D companion (target: 04_omni_voice_assistant.png / 01_dashboard_overview.png).
 * White glossy shell, deep-navy visor, cyan expressive eyes, ear-pods with light rings, chest cube emblem,
 * two articulated arms (shoulder → elbow → hand). Faces +Z.
 */
const white = new THREE.MeshPhysicalMaterial({ color: '#f1f4fa', metalness: 0.25, roughness: 0.22, clearcoat: 1, clearcoatRoughness: 0.15 })
const navy = new THREE.MeshPhysicalMaterial({ color: '#0a1430', metalness: 0.5, roughness: 0.2, clearcoat: 1 })
const joint = new THREE.MeshStandardMaterial({ color: '#1c2640', metalness: 0.7, roughness: 0.35 })
const CYAN = new THREE.Color('#18e7ff')
const AMBER = new THREE.Color('#ffb648')

function Arm({ side, armRef, elbowRef }: { side: 1 | -1; armRef: MutableRefObject<THREE.Group | null>; elbowRef: MutableRefObject<THREE.Group | null> }) {
  return (
    <group ref={armRef} position={[side * 0.66, 1.98, 0]}>
      <mesh material={joint}><sphereGeometry args={[0.16, 24, 16]} /></mesh>
      <mesh position-y={-0.27} material={white}><capsuleGeometry args={[0.105, 0.3, 8, 16]} /></mesh>
      <group ref={elbowRef} position-y={-0.54}>
        <mesh material={joint}><sphereGeometry args={[0.105, 20, 14]} /></mesh>
        <mesh position-y={-0.24} material={white}><capsuleGeometry args={[0.1, 0.26, 8, 16]} /></mesh>
        {/* hand: palm + thumb + finger block */}
        <group position-y={-0.5}>
          <mesh material={white} scale={[1, 1.1, 0.7]}><sphereGeometry args={[0.12, 20, 14]} /></mesh>
          <mesh position={[side * -0.1, 0.02, 0.05]} rotation-z={side * 0.6} material={white}><capsuleGeometry args={[0.035, 0.08, 6, 10]} /></mesh>
          {[-0.05, 0, 0.05].map(x => <mesh key={x} position={[x, -0.13, 0]} material={white}><capsuleGeometry args={[0.03, 0.08, 6, 10]} /></mesh>)}
        </group>
      </group>
    </group>
  )
}

export function OmniModel({ state, level, pedestal = true }: { state: OmniState; level: MutableRefObject<number>; pedestal?: boolean }) {
  const root = useRef<THREE.Group>(null)
  const head = useRef<THREE.Group>(null)
  const torso = useRef<THREE.Group>(null)
  const eyeL = useRef<THREE.Mesh>(null), eyeR = useRef<THREE.Mesh>(null)
  const mouth = useRef<THREE.Mesh>(null), mouthOpen = useRef<THREE.Mesh>(null)
  const armL = useRef<THREE.Group>(null), armR = useRef<THREE.Group>(null)
  const elbowL = useRef<THREE.Group>(null), elbowR = useRef<THREE.Group>(null)
  const ears = useRef<THREE.MeshBasicMaterial>(null)
  const nextBlink = useRef(2)
  const eyeMat = useMemo(() => new THREE.MeshBasicMaterial({ color: CYAN.clone().multiplyScalar(2.6), toneMapped: false }), [])
  const mouthMat = useMemo(() => new THREE.MeshBasicMaterial({ color: CYAN.clone().multiplyScalar(2.2), toneMapped: false }), [])
  const emblem = useMemo(() => {
    const g = new THREE.EdgesGeometry(new THREE.BoxGeometry(0.2, 0.2, 0.2))
    return g
  }, [])

  useFrame(({ clock, pointer }, dt) => {
    const t = clock.elapsedTime
    const k = Math.min(1, dt * 6)
    const L = (o: THREE.Object3D | null, x: number, y: number, z: number) => {
      if (!o) return
      o.rotation.x = THREE.MathUtils.lerp(o.rotation.x, x, k); o.rotation.y = THREE.MathUtils.lerp(o.rotation.y, y, k); o.rotation.z = THREE.MathUtils.lerp(o.rotation.z, z, k)
    }
    // ---- pose targets per state (arms: x = forward swing (negative = forward), z = sideways raise)
    let aL = [0.05, 0, -0.14], aR = [0.05, 0, 0.14], eL = [-0.25, 0, 0], eR = [-0.25, 0, 0]
    let headTilt = Math.sin(t * 0.7) * 0.04, headShake = 0, bob = Math.sin(t * 1.6) * 0.025, eyeScaleY = 1, eyeCol = CYAN
    switch (state) {
      case 'GREETING':
        aR = [-0.2, 0, 2.55]; eR = [0, 0, 0.35 + Math.sin(t * 9) * 0.45]; headTilt = 0.12; break
      case 'LISTENING':
        headTilt = 0.22; aL = [-0.4, 0, -0.5]; eL = [-1.6, 0, 0]; break // hand cupped toward the ear-pod
      case 'THINKING':
        aL = [-1.35, 0, 0.25]; eL = [-2.1, 0, 0]; headTilt = -0.15; eyeScaleY = 0.75; break // hand to chin
      case 'SPEAKING':
        aR = [-0.55 + Math.sin(t * 3) * 0.12, 0, 0.55]; eR = [-1.0, 0, 0]; break
      case 'EXPLAINING':
        aR = [-0.75, 0, 0.95]; eR = [-0.7, 0, -0.5]; aL = [-0.3, 0, -0.35]; eL = [-0.9, 0, 0]; headTilt = 0.08; break // open palm out
      case 'WARNING':
        aL = [-1.35, 0, -0.1]; aR = [-1.35, 0, 0.1]; eL = [-0.2, 0, 0]; eR = [-0.2, 0, 0]
        headShake = Math.sin(t * 10) * 0.12; eyeScaleY = 0.6; eyeCol = AMBER; break
      case 'CELEBRATING':
        aL = [0, 0, -2.6 + Math.sin(t * 8) * 0.15]; aR = [0, 0, 2.6 - Math.sin(t * 8) * 0.15]; eL = [0, 0, -0.3]; eR = [0, 0, 0.3]
        bob = Math.abs(Math.sin(t * 6)) * 0.12; eyeScaleY = 0.45; break
    }
    L(armL.current, aL[0], aL[1], aL[2]); L(armR.current, aR[0], aR[1], aR[2])
    L(elbowL.current, eL[0], eL[1], eL[2]); L(elbowR.current, eR[0], eR[1], eR[2])
    if (root.current) root.current.position.y = THREE.MathUtils.lerp(root.current.position.y, bob, k)
    if (torso.current) torso.current.scale.y = 1 + Math.sin(t * 1.6) * 0.012 // breathing
    // head: gentle tracking of the pointer + state tilt / shake
    if (head.current) {
      head.current.rotation.y = THREE.MathUtils.lerp(head.current.rotation.y, pointer.x * 0.35 + headShake, k)
      head.current.rotation.x = THREE.MathUtils.lerp(head.current.rotation.x, -pointer.y * 0.15 + (state === 'THINKING' ? -0.12 : 0), k)
      head.current.rotation.z = THREE.MathUtils.lerp(head.current.rotation.z, headTilt, k)
    }
    // eyes: blink + expression
    let blink = 1
    if (t > nextBlink.current) { const p = (t - nextBlink.current) / 0.16; blink = p < 1 ? Math.abs(1 - 2 * p) : 1; if (p >= 1) nextBlink.current = t + 2.5 + Math.random() * 3 }
    for (const e of [eyeL.current, eyeR.current]) if (e) e.scale.y = THREE.MathUtils.lerp(e.scale.y, eyeScaleY, k) * (blink < 1 ? Math.max(0.08, blink) : 1)
    eyeMat.color.lerp(eyeCol.clone().multiplyScalar(state === 'LISTENING' ? 3.4 : 2.6), k)
    mouthMat.color.copy(eyeMat.color).multiplyScalar(0.85)
    // mouth: driven by real audio level (0 when no audio is playing)
    const lv = Math.min(1, level.current * 4)
    if (mouthOpen.current) { mouthOpen.current.scale.y = 0.05 + lv * 1.2; mouthOpen.current.visible = lv > 0.02 }
    if (mouth.current) mouth.current.visible = lv <= 0.02
    if (ears.current) ears.current.color.copy(eyeMat.color).multiplyScalar(state === 'LISTENING' ? 0.8 + Math.sin(t * 6) * 0.4 : 0.6)
  })

  return (
    <group>
      <group ref={root}>
        {/* legs + feet */}
        {[-0.24, 0.24].map(x => (
          <group key={x} position={[x, 0, 0]}>
            <mesh position-y={0.62} material={joint}><capsuleGeometry args={[0.1, 0.32, 8, 14]} /></mesh>
            <RoundedBox args={[0.3, 0.2, 0.42]} radius={0.08} position={[0, 0.16, 0.05]} material={white} />
            <mesh position-y={0.9} material={white}><sphereGeometry args={[0.15, 20, 14]} /></mesh>
          </group>
        ))}
        {/* hips + torso */}
        <RoundedBox args={[0.78, 0.26, 0.5]} radius={0.12} position-y={1.08} material={joint} />
        <group ref={torso} position-y={1.2}>
          <mesh position-y={0.42} material={white} scale={[1, 1.08, 0.78]}><sphereGeometry args={[0.6, 40, 28]} /></mesh>
          <mesh position={[0, 0.48, 0.45]} rotation-x={Math.PI / 2} material={navy}><cylinderGeometry args={[0.2, 0.2, 0.04, 6]} /></mesh>
          <lineSegments geometry={emblem} position={[0, 0.48, 0.5]} rotation={[0.6, 0.78, 0]}>
            <lineBasicMaterial color={CYAN.clone().multiplyScalar(2.5)} toneMapped={false} />
          </lineSegments>
          <mesh position={[0, 0.06, 0.4]} rotation-x={Math.PI / 2 - 0.4}><torusGeometry args={[0.36, 0.012, 8, 40, Math.PI]} /><meshBasicMaterial color={CYAN.clone().multiplyScalar(1.6)} toneMapped={false} /></mesh>
        </group>
        <Arm side={-1} armRef={armL} elbowRef={elbowL} />
        <Arm side={1} armRef={armR} elbowRef={elbowR} />
        {/* neck + head */}
        <mesh position-y={2.08} material={joint}><cylinderGeometry args={[0.15, 0.18, 0.18, 20]} /></mesh>
        <group ref={head} position-y={2.72}>
          <RoundedBox args={[1.5, 1.2, 1.22]} radius={0.46} smoothness={6} material={white} />
          <RoundedBox args={[1.2, 0.82, 0.2]} radius={0.3} smoothness={6} position-z={0.54} material={navy} />
          <mesh ref={eyeL} position={[-0.28, 0.06, 0.65]} material={eyeMat} scale={[1, 1, 0.4]}><sphereGeometry args={[0.15, 24, 18]} /></mesh>
          <mesh ref={eyeR} position={[0.28, 0.06, 0.65]} material={eyeMat} scale={[1, 1, 0.4]}><sphereGeometry args={[0.15, 24, 18]} /></mesh>
          <mesh ref={mouth} position={[0, -0.2, 0.645]} rotation-z={Math.PI} material={mouthMat}><torusGeometry args={[0.11, 0.022, 8, 24, Math.PI]} /></mesh>
          <mesh ref={mouthOpen} position={[0, -0.21, 0.645]} material={mouthMat} scale={[1, 0.1, 0.3]}><sphereGeometry args={[0.09, 20, 14]} /></mesh>
          {[-1, 1].map(s => (
            <group key={s} position={[s * 0.78, 0, 0]} rotation-z={Math.PI / 2}>
              <mesh material={white}><cylinderGeometry args={[0.3, 0.3, 0.16, 32]} /></mesh>
              <mesh position-y={s * 0.085} material={navy}><cylinderGeometry args={[0.2, 0.2, 0.02, 32]} /></mesh>
              <mesh position-y={s * 0.096} rotation-x={Math.PI / 2}><torusGeometry args={[0.2, 0.025, 8, 36]} /><meshBasicMaterial ref={s === 1 ? ears : undefined} color={CYAN.clone().multiplyScalar(1.5)} toneMapped={false} /></mesh>
            </group>
          ))}
        </group>
      </group>
      {pedestal && (
        <group>
          <mesh position-y={-0.06}><cylinderGeometry args={[1.05, 1.15, 0.12, 64]} /><meshStandardMaterial color="#0d1833" metalness={0.8} roughness={0.3} /></mesh>
          <mesh position-y={0.005} rotation-x={-Math.PI / 2}><ringGeometry args={[0.95, 1.03, 64]} /><meshBasicMaterial color={CYAN.clone().multiplyScalar(2.4)} toneMapped={false} /></mesh>
          <HoloRings />
        </group>
      )}
    </group>
  )
}

function HoloRings() {
  const a = useRef<THREE.Mesh>(null), b = useRef<THREE.Mesh>(null)
  useFrame(({ clock }) => {
    for (const [m, off] of [[a.current, 0], [b.current, 0.5]] as const) {
      if (!m) continue
      const p = (clock.elapsedTime * 0.35 + off) % 1
      m.position.y = 0.02 + p * 0.5; m.scale.setScalar(1 - p * 0.15)
      ;(m.material as THREE.MeshBasicMaterial).opacity = 0.5 * (1 - p)
    }
  })
  return (
    <>
      <mesh ref={a} rotation-x={-Math.PI / 2}><ringGeometry args={[0.98, 1.0, 64]} /><meshBasicMaterial color={CYAN.clone().multiplyScalar(2)} transparent toneMapped={false} /></mesh>
      <mesh ref={b} rotation-x={-Math.PI / 2}><ringGeometry args={[0.98, 1.0, 64]} /><meshBasicMaterial color={CYAN.clone().multiplyScalar(2)} transparent toneMapped={false} /></mesh>
    </>
  )
}

/** Transparent canvas that frames OMNI either full-body (on its pedestal) or as an upper-body bust. */
export function OmniCanvas({ state, level, framing = 'full' }: { state: OmniState; level: MutableRefObject<number>; framing?: 'full' | 'bust' }) {
  const cam = framing === 'full' ? { position: [0.9, 2.0, 6.6] as [number, number, number], fov: 34 } : { position: [0.7, 2.2, 6.4] as [number, number, number], fov: 34 }
  const look: [number, number, number] = framing === 'full' ? [0, 1.65, 0] : [0, 2.0, 0]
  return (
    <Canvas dpr={[1, 1.75]} camera={cam} gl={{ alpha: true, antialias: true }} onCreated={({ camera }) => camera.lookAt(...look)}>
      <ambientLight intensity={0.55} />
      <directionalLight position={[3, 5, 4]} intensity={1.7} />
      <pointLight position={[-3, 2.5, 2]} color="#3478ff" intensity={30} distance={10} />
      <pointLight position={[2.5, 1, -2]} color="#9560ff" intensity={20} distance={8} />
      <group rotation-y={-0.18}><OmniModel state={state} level={level} pedestal={framing === 'full'} /></group>
      {/* bloom makes the canvas opaque; over the dashboard's live warehouse (full framing) the emissive materials glow on their own */}
      {framing === 'bust' && <EffectComposer multisampling={0}><Bloom mipmapBlur intensity={0.7} luminanceThreshold={1} /></EffectComposer>}
    </Canvas>
  )
}
