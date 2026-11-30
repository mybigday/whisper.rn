const clamp = (value: number): number => Math.max(-1, Math.min(1, value))

// Not `instanceof`: buffers and typed arrays may come from another realm
// (under Jest, a typed array's `.buffer` does)
const tagOf = (value: unknown): string =>
  Object.prototype.toString.call(value).slice(8, -1)

/**
 * Float samples in -1..1 to signed 16-bit PCM; values outside the range
 * saturate. The scale is the inverse of the native decode (sample / 32767).
 */
export function floatToPcm16(samples: Float32Array): Int16Array {
  const out = new Int16Array(samples.length)
  for (let i = 0; i < samples.length; i += 1) {
    out[i] = Math.round(clamp(samples[i] ?? 0) * 0x7fff)
  }
  return out
}

/**
 * Normalize raw audio to the signed 16-bit PCM bytes the native side reads.
 * `ArrayBuffer` and `Uint8Array` hold PCM bytes already, `Int16Array` holds
 * samples, `Float32Array` holds samples in -1..1.
 *
 * An odd byte length is passed on as it is: the native side reads whole
 * samples only, and audio that is still being received (a growing realtime
 * slice) can end in the middle of one.
 */
export function toPcm16ArrayBuffer(
  data: ArrayBuffer | Uint8Array | Int16Array | Float32Array,
): ArrayBuffer {
  switch (tagOf(data)) {
    case 'ArrayBuffer':
      return data as ArrayBuffer
    case 'Float32Array':
      return floatToPcm16(data as Float32Array).buffer as ArrayBuffer
    case 'Uint8Array':
    case 'Int16Array': {
      // A view may cover only part of its buffer, or a shared one the native
      // side does not take: copy exactly its bytes
      const { buffer, byteOffset, byteLength } = data as Uint8Array | Int16Array
      return new Uint8Array(buffer, byteOffset, byteLength).slice().buffer
    }
    default:
      // Anything else (from untyped callers) is not PCM: fail rather than guess
      throw new TypeError(
        'Invalid audio data: expected a base64 string, ArrayBuffer, Uint8Array, Int16Array or Float32Array',
      )
  }
}
