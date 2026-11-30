import {
  initParakeet,
  initWhisper,
  releaseAllParakeet,
  releaseAllWhisper,
} from '..'
import type { ParakeetContext } from '..'
import type { ParakeetContextLike } from '../realtime-transcription/types'

jest.mock('..', () => require('../jest-mock'))

Math.random = () => 0.5

type ParakeetContextCompatibility =
  ParakeetContext extends ParakeetContextLike ? true : false

const parakeetContextIsRealtimeCompatible: ParakeetContextCompatibility = true

// Captured before the JSI install removes the globals
const whisperInitMock = global.whisperInitContext as jest.MockedFunction<
  typeof global.whisperInitContext
>

const parakeetMocks = {
  init: global.parakeetInitContext as jest.MockedFunction<
    typeof global.parakeetInitContext
  >,
  release: global.parakeetReleaseContext as jest.MockedFunction<
    typeof global.parakeetReleaseContext
  >,
  releaseAll: global.parakeetReleaseAllContexts as jest.MockedFunction<
    typeof global.parakeetReleaseAllContexts
  >,
  transcribeFile: global.parakeetTranscribeFile as jest.MockedFunction<
    typeof global.parakeetTranscribeFile
  >,
  transcribeData: global.parakeetTranscribeData as jest.MockedFunction<
    typeof global.parakeetTranscribeData
  >,
  abort: global.parakeetAbortTranscribe as jest.MockedFunction<
    typeof global.parakeetAbortTranscribe
  >,
}

const whisperMocks = {
  transcribeFile: global.whisperTranscribeFile as jest.MockedFunction<
    typeof global.whisperTranscribeFile
  >,
  transcribeData: global.whisperTranscribeData as jest.MockedFunction<
    typeof global.whisperTranscribeData
  >,
  abort: global.whisperAbortTranscribe as jest.MockedFunction<
    typeof global.whisperAbortTranscribe
  >,
}

beforeEach(() => {
  jest.clearAllMocks()
})

test('provides the Whisper mock API', async () => {
  const context = await initWhisper({
    filePath: 'test.bin',
  })
  expect(context.id).toBe(1)
  const { promise } = context.transcribe('test.wav')
  expect(await promise).toEqual({
    language: 'en',
    isAborted: false,
    result: ' Test',
    segments: [{ text: ' Test', t0: 0, t1: 33 }],
  })
  await context.release()
  await releaseAllWhisper()
})

test('passes Whisper audioCtx (number or auto) to file and data transcription', async () => {
  const { transcribeFile, transcribeData } = whisperMocks
  const context = await initWhisper({ filePath: 'test.bin' })

  await context.transcribe('test.wav', { audioCtx: 768 }).promise
  expect(transcribeFile.mock.calls[0]![2]).toMatchObject({ audioCtx: 768 })

  await context.transcribe('test.wav', { audioCtx: 'auto' }).promise
  expect(transcribeFile.mock.calls[1]![2]).toMatchObject({ audioCtx: 'auto' })

  const audioData = new ArrayBuffer(3200)
  await context.transcribeData(audioData, { audioCtx: 'auto' }).promise
  expect(transcribeData.mock.calls[0]![1]).toMatchObject({ audioCtx: 'auto' })

  await context.transcribeData(audioData, { audioCtx: 0 }).promise
  expect(transcribeData.mock.calls[1]![1]).toMatchObject({ audioCtx: 0 })

  await context.release()
})

test('passes DTW options and reports whether DTW is on', async () => {
  const init = whisperInitMock
  init.mockImplementationOnce(async (contextId: number) => ({
    contextPtr: contextId,
    contextId,
    gpu: false,
    reasonNoGPU: '',
    dtw: true,
  }))
  const context = await initWhisper({ filePath: 'test.bin', dtwAheadsPreset: 'base.en' })
  expect(init).toHaveBeenCalledWith(
    expect.any(Number),
    expect.objectContaining({ dtwAheadsPreset: 'base.en' }),
  )
  expect(context.dtw).toBe(true)

  const plain = await initWhisper({ filePath: 'test.bin' })
  expect(init.mock.calls[init.mock.calls.length - 1]![1]).not.toHaveProperty('dtwAheadsPreset')
  expect(plain.dtw).toBe(false)
  await releaseAllWhisper()
})

test('passes cpu_mask and cpu_strict through to the native transcribe calls', async () => {
  const { transcribeFile, transcribeData } = whisperMocks
  const context = await initWhisper({ filePath: 'test.bin' })

  await context.transcribe('file:///audio/jfk.wav', {
    maxThreads: 2,
    cpu_mask: '0xC0',
    cpu_strict: true,
  }).promise
  expect(transcribeFile).toHaveBeenLastCalledWith(
    context.id,
    '/audio/jfk.wav',
    expect.objectContaining({
      maxThreads: 2,
      cpu_mask: '0xC0',
      cpu_strict: true,
      jobId: expect.any(Number),
    }),
  )

  const audioData = new Float32Array(16).buffer
  await context.transcribeData(audioData, { cpu_mask: '0xfc' }).promise
  const [, options] = transcribeData.mock.calls.at(-1)!
  expect(options).toMatchObject({ cpu_mask: '0xfc' })
  expect(options).not.toHaveProperty('cpu_strict')

  // Without the options nothing is added, so the native default path is kept
  await context.transcribe('file:///audio/jfk.wav').promise
  const [, , defaultOptions] = transcribeFile.mock.calls.at(-1)!
  expect(defaultOptions).not.toHaveProperty('cpu_mask')
  expect(defaultOptions).not.toHaveProperty('cpu_strict')

  await context.release()
})

test('gives every transcription its own job id and aborts by it', async () => {
  // Math.random is constant in this file: the ids must not come from it
  const whisper = await initWhisper({ filePath: 'test.bin' })
  const parakeet = await initParakeet({ filePath: 'parakeet.bin' })
  const audioData = new Int16Array(16).buffer

  const first = whisper.transcribe('file:///audio/jfk.wav')
  await first.promise
  await whisper.transcribeData(audioData).promise
  await parakeet.transcribe('file:///audio/jfk.wav').promise
  await parakeet.transcribeData(audioData).promise

  const ids = [
    whisperMocks.transcribeFile.mock.calls.at(-1)![2].jobId,
    whisperMocks.transcribeData.mock.calls.at(-1)![1].jobId,
    parakeetMocks.transcribeFile.mock.calls.at(-1)![2].jobId,
    parakeetMocks.transcribeData.mock.calls.at(-1)![1].jobId,
  ]
  expect(new Set(ids).size).toBe(ids.length)
  // Positive: the native side takes a negative id as "whichever job is running"
  ids.forEach((id) => {
    expect(Number.isInteger(id)).toBe(true)
    expect(id).toBeGreaterThan(0)
  })

  // A late stop() names its own job, not the one running by now
  await first.stop()
  expect(whisperMocks.abort).toHaveBeenCalledWith(whisper.id, ids[0])

  await whisper.release()
  await parakeet.release()
})

test('initializes and releases a Parakeet context', async () => {
  expect(parakeetContextIsRealtimeCompatible).toBe(true)

  const context = await initParakeet({
    filePath: 'file:///models/parakeet.bin',
    isBundleAsset: true,
    useGpu: false,
  })

  expect(parakeetMocks.init).toHaveBeenCalledWith(context.id, {
    filePath: '/models/parakeet.bin',
    isBundleAsset: true,
    useGpu: false,
  })
  expect(context).toMatchObject({
    gpu: false,
    reasonNoGPU: 'Mock Parakeet context',
  })

  await context.release()
  expect(parakeetMocks.release).toHaveBeenCalledWith(context.id)

  await releaseAllParakeet()
  expect(parakeetMocks.releaseAll).toHaveBeenCalledTimes(1)
})

test('transcribes Parakeet audio files and aborts the matching job', async () => {
  const context = await initParakeet({ filePath: 'parakeet.bin' })
  const task = context.transcribe('file:///audio/jfk.wav', {
    maxThreads: 3,
    audioCtx: 1500,
  })

  expect(parakeetMocks.transcribeFile).toHaveBeenCalledTimes(1)
  const [contextId, path, options] = parakeetMocks.transcribeFile.mock.calls[0]!
  expect(contextId).toBe(context.id)
  expect(path).toBe('/audio/jfk.wav')
  expect(options).toMatchObject({ maxThreads: 3, audioCtx: 1500 })
  expect(options.jobId).toEqual(expect.any(Number))
  await expect(task.promise).resolves.toEqual({
    language: '',
    result: ' Parakeet test',
    segments: [{ text: ' Parakeet test', t0: 0, t1: 1101 }],
    isAborted: false,
  })

  await task.stop()
  expect(parakeetMocks.abort).toHaveBeenCalledWith(context.id, options.jobId)
})

test('transcribes Parakeet ArrayBuffer and base64 audio data', async () => {
  const context = await initParakeet({ filePath: 'parakeet.bin' })
  const audioData = new Int16Array([0, 8192, -8192]).buffer

  await context.transcribeData(audioData, { maxThreads: 2 }).promise
  expect(parakeetMocks.transcribeData).toHaveBeenLastCalledWith(
    context.id,
    expect.objectContaining({ maxThreads: 2, jobId: expect.any(Number) }),
    audioData,
  )

  await context.transcribeData('AAAAAA==').promise
  const decodedData = parakeetMocks.transcribeData.mock.calls[1]![2]
  expect(Array.from(new Uint8Array(decodedData))).toEqual([0, 0, 0, 0])
})

test('rejects remote Parakeet models and audio files', async () => {
  await expect(
    initParakeet({ filePath: 'https://example.com/parakeet.bin' }),
  ).rejects.toThrow('Remote Parakeet models are not supported')

  const context = await initParakeet({ filePath: 'parakeet.bin' })
  expect(() => context.transcribe('https://example.com/jfk.wav')).toThrow(
    'Parakeet remote audio files are not supported',
  )
})

describe('WhisperVadStream', () => {
  it('copies pushed audio, so the caller can reuse its buffer', async () => {
    const { initWhisperVad } = require('../jest-mock')
    const context = await initWhisperVad({ filePath: 'vad.bin' })
    const stream = await context.createStream()
    const buffer = new Int16Array(512).fill(3000)
    const first = stream.push(new Uint8Array(buffer.buffer))
    buffer.fill(0) // reused for the next chunk before the first push ran
    const second = stream.push(new Uint8Array(buffer.buffer))
    expect(await first).toEqual([0.9])
    expect(await second).toEqual([0.05])
    await stream.release()
  })
})

describe('multiple WhisperVadStreams on one context', () => {
  it('keeps each stream independent while pushes interleave', async () => {
    const { initWhisperVad } = require('../jest-mock')
    const context = await initWhisperVad({ filePath: 'vad.bin' })
    const speech = await context.createStream()
    const silence = await context.createStream()
    expect(speech.id).not.toBe(silence.id)

    // Half hops: each stream only completes a hop on its second push, so a
    // shared buffer would mix the two signals into one probability.
    const loud = new Int16Array(256).fill(3000)
    const quiet = new Int16Array(256)
    const pushes = [
      speech.push(new Uint8Array(loud.buffer)),
      silence.push(new Uint8Array(quiet.buffer)),
      speech.push(new Uint8Array(loud.buffer)),
      silence.push(new Uint8Array(quiet.buffer)),
    ]
    expect(await Promise.all(pushes)).toEqual([[], [], [0.9], [0.05]])

    // Releasing one stream leaves the other usable
    await silence.release()
    expect(await speech.push(new Uint8Array(new Int16Array(512).fill(3000).buffer))).toEqual([0.9])
    await speech.release()
  })
})
