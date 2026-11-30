import { Buffer } from 'safe-buffer'
import { initWhisper } from '..'

jest.mock('..', () => require('../jest-mock'))

const transcribeData = global.whisperTranscribeData as jest.MockedFunction<
  typeof global.whisperTranscribeData
>

// The signed 16-bit samples the native side received; it only takes an ArrayBuffer
const nativeSamples = (): number[] => {
  const audioData = transcribeData.mock.calls[0]![2]
  expect(Object.prototype.toString.call(audioData)).toBe('[object ArrayBuffer]')
  return Array.from(new Int16Array(audioData))
}

const samples = [0, 1000, -1000]
const pcmBytes = () => new Uint8Array(new Int16Array(samples).buffer)

beforeEach(() => {
  jest.clearAllMocks()
})

test('converts Float32Array input before calling native code', async () => {
  const context = await initWhisper({ filePath: 'test.bin' })

  await context.transcribeData(new Float32Array([0, 0.25, -1])).promise

  expect(transcribeData).toHaveBeenCalledTimes(1)
  expect(nativeSamples()).toEqual([0, 8192, -32767])
})

test('passes Int16Array samples to native code', async () => {
  const context = await initWhisper({ filePath: 'test.bin' })

  await context.transcribeData(new Int16Array(samples)).promise

  expect(nativeSamples()).toEqual(samples)
})

test('passes Uint8Array PCM bytes to native code as an ArrayBuffer', async () => {
  const context = await initWhisper({ filePath: 'test.bin' })

  await context.transcribeData(pcmBytes()).promise

  expect(nativeSamples()).toEqual(samples)
})

test('passes an ArrayBuffer to native code as it is', async () => {
  const context = await initWhisper({ filePath: 'test.bin' })
  const { buffer } = new Int16Array(samples)

  await context.transcribeData(buffer).promise

  expect(transcribeData.mock.calls[0]![2]).toBe(buffer)
})

test('decodes base64 PCM before calling native code', async () => {
  const context = await initWhisper({ filePath: 'test.bin' })
  const base64 = Buffer.from(Array.from(pcmBytes())).toString('base64')

  await context.transcribeData(base64).promise

  expect(nativeSamples()).toEqual(samples)
})

test('leaves an odd byte length to native code', async () => {
  const context = await initWhisper({ filePath: 'test.bin' })

  // 3 bytes once decoded
  await context.transcribeData('test').promise

  expect(transcribeData.mock.calls[0]![2].byteLength).toBe(3)
})

test('rejects data that is not PCM without calling native code', async () => {
  const context = await initWhisper({ filePath: 'test.bin' })

  expect(() =>
    context.transcribeData(new Float64Array(2) as unknown as ArrayBuffer),
  ).toThrow(TypeError)
  expect(transcribeData).not.toHaveBeenCalled()
})
