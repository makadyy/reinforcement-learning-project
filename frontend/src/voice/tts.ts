/**
 * Voice generation: fetches OMNI's offline TTS from the backend and decodes it.
 * Results are cached (LRU) so a repeated phrase never hits the server twice.
 */
const MAX = 40
const cache = new Map<string, Promise<AudioBuffer>>()

export async function synthesize(ac: BaseAudioContext, text: string, rate: number): Promise<AudioBuffer> {
  const key = `${rate}|${text}`
  const hit = cache.get(key)
  if (hit) { cache.delete(key); cache.set(key, hit); return hit }
  const p = (async () => {
    const res = await fetch('/api/v1/ext/voice_interaction/speak', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, rate }),
      signal: AbortSignal.timeout(10_000),   // a hung backend must never jam the speech queue
    })
    if (!res.ok) throw new Error(res.status === 503 ? 'TTS engine not installed on the backend' : `TTS failed (${res.status})`)
    const data = await res.json()
    const bytes = Uint8Array.from(atob(data.audio_base64), c => c.charCodeAt(0))
    return ac.decodeAudioData(bytes.buffer)
  })()
  cache.set(key, p)
  p.catch(() => cache.delete(key))
  while (cache.size > MAX) cache.delete(cache.keys().next().value as string)
  return p
}
