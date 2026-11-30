import { runInNewContext } from 'vm'
import { floatToPcm16, toPcm16ArrayBuffer } from '../pcm'

const tagOf = (value: unknown) => Object.prototype.toString.call(value)

test('converts normalized float samples to signed 16-bit PCM', () => {
  const result = floatToPcm16(
    new Float32Array([0, 0.25, -0.25, 1, -1, 2, -2]),
  )

  expect(Array.from(result)).toEqual([
    0, 8192, -8192, 32767, -32767, 32767, -32767,
  ])
})

test('saturates infinite samples and silences NaN', () => {
  const result = floatToPcm16(new Float32Array([Infinity, -Infinity, NaN]))

  expect(Array.from(result)).toEqual([32767, -32767, 0])
})

test('passes an ArrayBuffer through without copying', () => {
  const input = new Int16Array([1, 2]).buffer

  expect(toPcm16ArrayBuffer(input)).toBe(input)
})

test('copies only the selected Int16Array range', () => {
  const input = new Int16Array([1, 2, 3, 4])
  const result = toPcm16ArrayBuffer(input.subarray(1, 3))

  expect(Array.from(new Int16Array(result))).toEqual([2, 3])
})

test('reads a Uint8Array as PCM bytes, only its selected range', () => {
  // One byte before the samples: the range starts at an odd offset
  const bytes = new Uint8Array(5)
  bytes.set(new Uint8Array(new Int16Array([2, 3]).buffer), 1)
  const result = toPcm16ArrayBuffer(bytes.subarray(1))

  expect(tagOf(result)).toBe('[object ArrayBuffer]')
  expect(Array.from(new Int16Array(result))).toEqual([2, 3])
})

test('converts only the selected Float32Array range', () => {
  const input = new Float32Array([1, 0.25, -1, 0])
  const result = toPcm16ArrayBuffer(input.subarray(1, 3))

  expect(Array.from(new Int16Array(result))).toEqual([8192, -32767])
})

test('copies a view of a SharedArrayBuffer into an ArrayBuffer', () => {
  const input = new Int16Array(new SharedArrayBuffer(4))
  input.set([1, 2])
  const result = toPcm16ArrayBuffer(input)

  expect(tagOf(result)).toBe('[object ArrayBuffer]')
  expect(Array.from(new Int16Array(result))).toEqual([1, 2])
})

test('accepts typed arrays from another realm', () => {
  const floats = runInNewContext('new Float32Array([0.25, -1])')
  const bytes = runInNewContext('new Uint8Array([1, 0, 2, 0])')

  expect(Array.from(new Int16Array(toPcm16ArrayBuffer(floats)))).toEqual([
    8192, -32767,
  ])
  expect(Array.from(new Int16Array(toPcm16ArrayBuffer(bytes)))).toEqual([1, 2])
})

test('passes an odd byte length on, as the native side ignores the last byte', () => {
  expect(toPcm16ArrayBuffer(new ArrayBuffer(3)).byteLength).toBe(3)
  expect(toPcm16ArrayBuffer(new Uint8Array(3)).byteLength).toBe(3)
})

test('rejects other kinds of data', () => {
  const inputs = [
    [0, 1],
    new Float64Array(2),
    new Int32Array(2),
    new DataView(new ArrayBuffer(2)),
    null,
    undefined,
  ]

  inputs.forEach((input) => {
    expect(() => toPcm16ArrayBuffer(input as unknown as ArrayBuffer)).toThrow(
      TypeError,
    )
  })
})
