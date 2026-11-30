import { RealtimeTranscriber } from '../RealtimeTranscriber'
import { RingBufferVad } from '../RingBufferVad'
import { JestAudioStreamAdapter } from '../adapters/JestAudioStreamAdapter'
import { VAD_PRESETS } from '../types'
import type { ParakeetTranscribeOptions } from '../../index'

// Mock WavFileWriter
const mockWavFileWriter = {
  initialize: jest.fn().mockResolvedValue(undefined),
  appendAudioData: jest.fn().mockResolvedValue(undefined),
  finalize: jest.fn().mockResolvedValue(undefined),
  cancel: jest.fn().mockResolvedValue(undefined),
}

jest.mock('../../utils/WavFileWriter', () => ({
  WavFileWriter: jest.fn().mockImplementation(() => mockWavFileWriter),
}))

describe('RealtimeTranscriber', () => {
  let transcriber: RealtimeTranscriber
  let mockWhisperContext: any
  let mockWhisperVadContext: any
  let realVadContext: RingBufferVad
  let mockAudioStream: JestAudioStreamAdapter
  let mockFs: any
  let mockCallbacks: any

  // Helper function to create audio data with ArrayBuffer for transcription tests
  const createAudioData = (size: number): Uint8Array => {
    const audioData = new Uint8Array(size)
    audioData.fill(1)
    return audioData
  }

  beforeEach(() => {
    jest.clearAllMocks()
    // Use real timers for more stable async testing
    jest.useRealTimers()

    // Mock Whisper context
    mockWhisperContext = {
      transcribeData: jest.fn(() => ({
        stop: jest.fn(),
        promise: Promise.resolve({
          isAborted: false,
          result: 'Test transcription',
          segments: [{ text: 'Test transcription', t0: 0, t1: 1000 }],
        }),
      })),
    }

    // Mock Whisper VAD context (low level)
    mockWhisperVadContext = {
      detectSpeechData: jest.fn(() =>
        Promise.resolve([{ t0: 0, t1: 1000 }])
      ),
    }

    // Initialize real RingBufferVad with mocked low-level context
    realVadContext = new RingBufferVad(mockWhisperVadContext, {
      vadOptions: VAD_PRESETS.default,
      vadPreset: 'default',
    })

    // Mock audio stream - disable automatic streaming by setting maxChunks to 0 explicitly
    mockAudioStream = new JestAudioStreamAdapter({
      chunkSize: 3200,
      chunkInterval: 100,
      generateSilence: false,
    })

    // Override the startStreaming method to prevent automatic streaming during tests
    mockAudioStream['startStreaming'] = jest.fn()

    // Mock filesystem
    mockFs = {
      readFile: jest.fn(),
      exists: jest.fn(),
      unlink: jest.fn(),
    }

    // Mock callbacks
    mockCallbacks = {
      onTranscribe: jest.fn(),
      onVad: jest.fn(),
      onError: jest.fn(),
      onStatusChange: jest.fn(),
      onStatsUpdate: jest.fn(),
    }

    transcriber = new RealtimeTranscriber(
      {
        whisperContext: mockWhisperContext,
        vadContext: realVadContext,
        audioStream: mockAudioStream,
        fs: mockFs,
      },
      {
        audioSliceSec: 2,
        audioMinSec: 0.5,
        maxSlicesInMemory: 3,
      },
      mockCallbacks
    )
  })

  afterEach(async () => {
    await transcriber.release()
  })

  describe('initialization', () => {
    it('should initialize with default options', () => {
      const basicTranscriber = new RealtimeTranscriber({
        whisperContext: mockWhisperContext,
        audioStream: mockAudioStream,
      })

      expect(basicTranscriber.getStatistics()).toEqual({
        isActive: false,
        isTranscribing: false,
        vadEnabled: false,
        audioStats: expect.any(Object),
        vadStats: expect.any(Object),
        sliceStats: expect.any(Object),
      })
    })

    it('should initialize with custom options', () => {
      const customTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          vadContext: realVadContext,
          audioStream: mockAudioStream,
        },
        {
          audioSliceSec: 5,
          audioMinSec: 2,
          maxSlicesInMemory: 5,
        }
      )

      expect(customTranscriber.getStatistics().vadEnabled).toBe(true)
    })

    it('should enable VAD when vadContext is provided', () => {
      const presetTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          vadContext: realVadContext,
          audioStream: mockAudioStream,
        },
        {}
      )

      // The preset should be applied
      expect(presetTranscriber.getStatistics().vadEnabled).toBe(true)
    })
  })

  describe('lifecycle management', () => {
    it('should start and stop transcription', async () => {
      expect(transcriber.getStatistics().isActive).toBe(false)

      await transcriber.start()
      expect(transcriber.getStatistics().isActive).toBe(true)
      expect(mockCallbacks.onStatusChange).toHaveBeenCalledWith(true)

      await transcriber.stop()
      expect(transcriber.getStatistics().isActive).toBe(false)
      expect(mockCallbacks.onStatusChange).toHaveBeenCalledWith(false)
    })

    it('should handle multiple start calls', async () => {
      await transcriber.start()

      await expect(transcriber.start()).rejects.toThrow('Realtime transcription is already active')
    })

    it('should handle stop when not active', async () => {
      // Should not throw
      await expect(transcriber.stop()).resolves.not.toThrow()
    })

    it('should initialize audio stream on start', async () => {
      const initializeSpy = jest.spyOn(mockAudioStream, 'initialize')
      const startSpy = jest.spyOn(mockAudioStream, 'start')

      await transcriber.start()

      expect(initializeSpy).toHaveBeenCalledWith({
        sampleRate: 16000,
        channels: 1,
        bitsPerSample: 16,
        audioSource: 6,
        bufferSize: 16 * 1024,
      })
      expect(startSpy).toHaveBeenCalled()
    })

    it('should stop audio stream on stop', async () => {
      const stopSpy = jest.spyOn(mockAudioStream, 'stop')

      await transcriber.start()
      await transcriber.stop()

      expect(stopSpy).toHaveBeenCalled()
    })
  })

  describe('audio processing', () => {
    let audioTranscriber: RealtimeTranscriber
    let testAudioStream: JestAudioStreamAdapter

    beforeEach(async () => {
      // Use clean audio stream
      testAudioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })

      // Initialize without VAD to test raw audio accumulation
      audioTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          audioStream: testAudioStream,
          fs: mockFs,
        },
        {
          logger: console.log,
        },
        mockCallbacks
      )
      await audioTranscriber.start()
    })

    afterEach(async () => {
      await audioTranscriber.release()
    })

    it('should process audio data from stream', async () => {
      const testData = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])
      testAudioStream.simulateDataChunk(testData)

      // Fast forward to allow processing
      await new Promise(resolve => setTimeout(resolve, 100))

      const stats = audioTranscriber.getStatistics()
      expect(stats.audioStats.accumulatedSamples).toBeGreaterThan(0)
    })

    it('should accumulate audio data', async () => {
      const chunk1 = new Uint8Array([1, 2, 3, 4])
      const chunk2 = new Uint8Array([5, 6, 7, 8])

      testAudioStream.simulateDataChunk(chunk1)
      testAudioStream.simulateDataChunk(chunk2)

      await new Promise(resolve => setTimeout(resolve, 100))

      const stats = audioTranscriber.getStatistics()
      expect(stats.audioStats.accumulatedSamples).toBeGreaterThan(0)
    })

    it('should write to WAV file when configured', async () => {
      // Create a new audio stream instance for this test to avoid interference
      const audioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })

      const wavTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          audioStream,
          fs: mockFs,
        },
        {
          audioOutputPath: 'test.wav',
        }
      )

      await wavTranscriber.start()

      // Verify that the audio stream is recording and initialized
      expect(testAudioStream.isRecording()).toBe(true)

      // Use any data size - the WAV writer should be called for any audio data
      const testData = new Uint8Array(100)
      testData.fill(1)
      audioStream.simulateDataChunk(testData)

      expect(mockWavFileWriter.initialize).toHaveBeenCalled()
      expect(mockWavFileWriter.appendAudioData).toHaveBeenCalled()

      await wavTranscriber.stop()
      await wavTranscriber.release()
    })
  })

  describe('VAD processing', () => {
    beforeEach(async () => {
      await transcriber.start()
    })

    it('should detect speech when VAD is enabled', async () => {
      mockWhisperVadContext.detectSpeechData.mockResolvedValue([{ t0: 0, t1: 1000 }])

      // Use larger data to trigger processing (at least 3200 bytes)
      const audioData = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 100))

      expect(mockWhisperVadContext.detectSpeechData).toHaveBeenCalled()
      expect(mockCallbacks.onVad).toHaveBeenCalled()
    })

    it('should trigger transcription on speech detection', async () => {
      mockWhisperVadContext.detectSpeechData.mockResolvedValue([{ t0: 0, t1: 1000 }])

      const audioData = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 100))

      expect(mockWhisperContext.transcribeData).toHaveBeenCalled()
      expect(mockCallbacks.onTranscribe).toHaveBeenCalled()
    })

    it('should include VAD event in transcribe events', async () => {
      mockWhisperVadContext.detectSpeechData.mockResolvedValue([{ t0: 0, t1: 1000 }])

      const audioData = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 100))

      expect(mockCallbacks.onTranscribe).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'transcribe',
          vadEvent: expect.objectContaining({
            type: expect.stringMatching(/^(speech_start|speech_continue|speech_end|silence)$/),
            confidence: expect.any(Number),
            timestamp: expect.any(Number),
            sliceIndex: expect.any(Number),
          }),
        })
      )
    })

    it('should emit speech_continue events', async () => {
      mockWhisperVadContext.detectSpeechData.mockResolvedValue([{ t0: 0, t1: 1000 }])

      // First chunk - Start
      const audioData1 = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData1)
      await new Promise(resolve => setTimeout(resolve, 100))

      // Second chunk - Continue
      const audioData2 = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData2)
      await new Promise(resolve => setTimeout(resolve, 100))

      expect(mockCallbacks.onVad).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'speech_continue'
        })
      )
    })

    it('should report VAD event duration from the audio in the slice', async () => {
      mockWhisperVadContext.detectSpeechData.mockResolvedValue([{ t0: 0, t1: 1000 }])

      // 2 x 0.5 s, less than the 2 s slice
      mockAudioStream.simulateDataChunk(createAudioData(16000))
      await new Promise(resolve => setTimeout(resolve, 100))
      mockAudioStream.simulateDataChunk(createAudioData(16000))
      await new Promise(resolve => setTimeout(resolve, 100))

      const events = mockCallbacks.onVad.mock.calls.map(([event]: any[]) => event)
      const continueEvent = events.find((event: any) => event.type === 'speech_continue')
      expect(continueEvent?.duration).toBeGreaterThan(0)
      events.forEach((event: any) => expect(event.duration).toBeLessThanOrEqual(1))
    })

    it('should handle VAD processing errors', async () => {
      // Mock the underlying VAD context to throw an error
      mockWhisperVadContext.detectSpeechData.mockRejectedValueOnce(new Error('VAD error'))

      const audioData = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete - wait longer for error handling
      await new Promise(resolve => setTimeout(resolve, 200))

      expect(mockCallbacks.onError).toHaveBeenCalledWith(
        expect.stringContaining('VAD processing error')
      )
    })

    it('should skip VAD when disabled', async () => {
      // Create a fresh audio stream for this test
      const testAudioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })

      const noVadTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          audioStream: testAudioStream,
        },
        {},
        mockCallbacks
      )

      await noVadTranscriber.start()

      const audioData = createAudioData(16000)
      testAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 100))

      expect(mockCallbacks.onVad).not.toHaveBeenCalled()
      expect(mockCallbacks.onTranscribe).toHaveBeenCalled() // Should still transcribe without VAD

      await noVadTranscriber.stop()
      await noVadTranscriber.release()
    })
  })

  describe('transcription processing', () => {
    beforeEach(async () => {
      await transcriber.start()
    })

    it('should process transcription queue', async () => {
      const audioData = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 100))

      expect(mockWhisperContext.transcribeData).toHaveBeenCalled()
      expect(mockCallbacks.onTranscribe).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'transcribe',
          data: expect.objectContaining({
            result: 'Test transcription',
          }),
        })
      )
    })

    it('should handle transcription errors', async () => {
      // Create a promise that will be rejected
      const rejectedPromise = Promise.reject(new Error('Transcription error'))
      // Catch the promise to prevent unhandled rejection
      rejectedPromise.catch(() => { })

      mockWhisperContext.transcribeData.mockReturnValue({
        stop: jest.fn(),
        promise: rejectedPromise,
      })

      const audioData = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 100))

      expect(mockCallbacks.onError).toHaveBeenCalledWith(
        expect.stringContaining('Transcription error')
      )
    })

    it('should build prompts from previous transcriptions', async () => {
      // Create a fresh audio stream for this test
      const testAudioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })

      const promptTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          audioStream: testAudioStream,
        },
        {
          promptPreviousSlices: true,
          initialPrompt: 'Initial prompt',
        }
      )

      await promptTranscriber.start()

      const audioData = createAudioData(16000)
      testAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 50))

      expect(mockWhisperContext.transcribeData).toHaveBeenCalledWith(
        expect.anything(),
        {
          onProgress: undefined,
          prompt: expect.stringContaining('Initial prompt'),
        }
      )

      await promptTranscriber.stop()
      await promptTranscriber.release()
    })

    it('should pass audioCtx through to Whisper', async () => {
      const testAudioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })
      testAudioStream['startStreaming'] = jest.fn()

      const whisperTranscriber = new RealtimeTranscriber(
        { whisperContext: mockWhisperContext, audioStream: testAudioStream },
        { transcribeOptions: { maxThreads: 2, audioCtx: 'auto' } },
      )

      await whisperTranscriber.start()

      try {
        testAudioStream.simulateDataChunk(createAudioData(16000))
        await new Promise(resolve => setTimeout(resolve, 50))

        expect(mockWhisperContext.transcribeData).toHaveBeenCalledWith(
          expect.any(ArrayBuffer),
          expect.objectContaining({ maxThreads: 2, audioCtx: 'auto' }),
        )
      } finally {
        await whisperTranscriber.release()
      }
    })

    it('should not pass Whisper-only audioCtx auto to Parakeet', async () => {
      const testAudioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })
      testAudioStream['startStreaming'] = jest.fn()

      const mockParakeetContext = {
        transcribeData: jest.fn(
          (_data: ArrayBuffer, _options: ParakeetTranscribeOptions) => ({
            stop: jest.fn().mockResolvedValue(undefined),
            promise: Promise.resolve({
              isAborted: false,
              language: '',
              result: 'Parakeet transcription',
              segments: [],
            }),
          }),
        ),
      }
      const parakeetTranscriber = new RealtimeTranscriber(
        { parakeetContext: mockParakeetContext, audioStream: testAudioStream },
        { transcribeOptions: { maxThreads: 2, audioCtx: 'auto' } },
      )

      await parakeetTranscriber.start()

      try {
        testAudioStream.simulateDataChunk(createAudioData(16000))
        await new Promise(resolve => setTimeout(resolve, 50))

        expect(mockParakeetContext.transcribeData).toHaveBeenCalledTimes(1)
        const options = mockParakeetContext.transcribeData.mock.calls[0]![1]
        expect(options).toEqual({ maxThreads: 2 })
      } finally {
        await parakeetTranscriber.release()
      }
    })

    it('should use Parakeet options without Whisper-only options', async () => {
      const testAudioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })
      testAudioStream['startStreaming'] = jest.fn()

      const mockParakeetContext = {
        transcribeData: jest.fn(
          (_data: ArrayBuffer, _options: ParakeetTranscribeOptions) => ({
            stop: jest.fn().mockResolvedValue(undefined),
            promise: Promise.resolve({
              isAborted: false,
              language: '',
              result: 'Parakeet transcription',
              segments: [
                { text: 'Parakeet transcription', t0: 0, t1: 1000 },
              ],
            }),
          }),
        ),
      }
      const onTranscribe = jest.fn()
      const parakeetTranscriber = new RealtimeTranscriber(
        {
          parakeetContext: mockParakeetContext,
          audioStream: testAudioStream,
        },
        {
          transcribeOptions: { maxThreads: 2, audioCtx: 1500 },
          initialPrompt: 'This prompt should be ignored',
          promptPreviousSlices: true,
        },
        { onTranscribe },
      )

      await parakeetTranscriber.start()

      try {
        testAudioStream.simulateDataChunk(createAudioData(16000))
        await new Promise(resolve => setTimeout(resolve, 50))

        expect(mockParakeetContext.transcribeData).toHaveBeenCalledTimes(1)
        expect(mockParakeetContext.transcribeData).toHaveBeenCalledWith(
          expect.any(ArrayBuffer),
          expect.objectContaining({ maxThreads: 2, audioCtx: 1500 }),
        )

        const transcribeOptions =
          mockParakeetContext.transcribeData.mock.calls[0]![1]
        expect(transcribeOptions).not.toHaveProperty('prompt')
        expect(transcribeOptions).not.toHaveProperty('onProgress')
        expect(onTranscribe).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'transcribe',
            data: expect.objectContaining({
              result: 'Parakeet transcription',
            }),
          }),
        )
      } finally {
        await parakeetTranscriber.release()
      }
    })
  })

  describe('auto-slicing', () => {
    beforeEach(async () => {
      await transcriber.start()
    })

    it('should auto-slice on speech end', async () => {
      // 1. Simulate Speech Start
      mockWhisperVadContext.detectSpeechData.mockResolvedValueOnce([{ t0: 0, t1: 1000 }]) // Speech

      const audioData = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData)
      await new Promise(resolve => setTimeout(resolve, 50))

      // 2. Simulate Silence to trigger Speech End
      mockWhisperVadContext.detectSpeechData.mockResolvedValueOnce([]) // Silence

      const silenceData = new Uint8Array(16000)
      silenceData.fill(0)
      mockAudioStream.simulateDataChunk(silenceData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 150)) // Wait for minSilenceDuration(100ms)

      // Should trigger auto-slice if conditions are met
      expect(mockCallbacks.onVad).toHaveBeenCalled()
    })

    it('should respect minimum duration for auto-slice', async () => {
      const shortTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          vadContext: realVadContext,
          audioStream: mockAudioStream,
        },
        {
          audioMinSec: 2.0,
        }
      )

      await shortTranscriber.start()

      const audioData = new Uint8Array(16000)
      audioData.fill(1)
      mockAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 100))

      // Should not transcribe due to minimum duration
      expect(mockCallbacks.onTranscribe).not.toHaveBeenCalled()

      await shortTranscriber.stop()
      await shortTranscriber.release()
    })

    it('should force next slice manually', async () => {
      const audioData = new Uint8Array(16000)
      audioData.fill(1)
      mockAudioStream.simulateDataChunk(audioData)

      await transcriber.nextSlice()

      expect(mockCallbacks.onTranscribe).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'start',
        })
      )
    })
  })

  describe('configuration updates', () => {
    it('should update callbacks', () => {
      const newCallbacks = {
        onTranscribe: jest.fn(),
        onError: jest.fn(),
      }

      transcriber.updateCallbacks(newCallbacks)

      // Test that new callbacks are used
      transcriber.updateCallbacks({ onError: jest.fn() })
      // Should not throw
    })

    it('should update VAD options', () => {
      const newVadOptions = {
        threshold: 0.8,
        minSpeechDurationMs: 500,
      }

      transcriber.updateVadOptions(newVadOptions)

      // Verify options updated in RingBufferVad
      // We can check by spying on detectSpeechData later, or just access private property if we cast
      expect((realVadContext as any).options.vadOptions.threshold).toBe(0.8)
    })
  })

  describe('statistics and monitoring', () => {
    it('should provide comprehensive statistics', () => {
      const stats = transcriber.getStatistics()

      expect(stats).toEqual({
        isActive: false,
        isTranscribing: false,
        vadEnabled: true,
        audioStats: expect.any(Object),
        vadStats: expect.any(Object),
        sliceStats: expect.any(Object),
      })
    })

    it('should update statistics during operation', async () => {
      await transcriber.start()

      // Simulate active speech so that samples are accumulated
      mockWhisperVadContext.detectSpeechData.mockResolvedValueOnce([{ t0: 0, t1: 1000 }])

      // Use larger data to enable VAD detection
      const audioData = createAudioData(16000)
      mockAudioStream.simulateDataChunk(audioData)

      await new Promise(resolve => setTimeout(resolve, 100))

      const afterStats = transcriber.getStatistics()
      expect(afterStats.audioStats.accumulatedSamples).toBeGreaterThan(0)
    })

    it('should emit stats updates', async () => {
      await transcriber.start()

      expect(mockCallbacks.onStatsUpdate).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'status_change',
        })
      )
    })

    it('should provide transcription results', async () => {
      await transcriber.start()

      const audioData = new Uint8Array(16000)
      audioData.fill(1)
      mockAudioStream.simulateDataChunk(audioData)

      // Allow processing to complete
      await new Promise(resolve => setTimeout(resolve, 100))

      const results = transcriber.getTranscriptionResults()
      expect(results.length).toBeGreaterThanOrEqual(0)
    })
  })

  describe('result history retention', () => {
    // Drives `count` slices through the real pipeline (no VAD): each chunk is shorter than
    // initRealtimeAfterMs so only the forced, final transcription per slice is queued.
    const createHistoryHarness = (options: Record<string, unknown> = {}) => {
      let sliceCounter = 0
      const whisperContext: any = {
        transcribeData: jest.fn(() => {
          const text = `slice ${sliceCounter}`
          sliceCounter += 1
          return {
            stop: jest.fn(),
            promise: Promise.resolve({
              isAborted: false,
              result: text,
              language: 'en',
              segments: [{ text, t0: 0, t1: 1000 }],
            }),
          }
        }),
      }
      const audioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })
      audioStream['startStreaming'] = jest.fn()
      const historyTranscriber = new RealtimeTranscriber(
        { whisperContext, audioStream },
        { audioSliceSec: 1, maxSlicesInMemory: 3, ...options },
      )

      const runFinalSlices = async (count: number) => {
        for (let i = 0; i < count; i += 1) {
          audioStream.simulateDataChunk(createAudioData(3200))
          // eslint-disable-next-line no-await-in-loop
          await historyTranscriber.nextSlice()
          // eslint-disable-next-line no-await-in-loop
          await historyTranscriber['processingPromise']
        }
      }

      const lastPrompt = (): string | undefined => {
        const { calls } = whisperContext.transcribeData.mock
        return calls[calls.length - 1]?.[1]?.prompt
      }

      return { transcriber: historyTranscriber, whisperContext, runFinalSlices, lastPrompt }
    }

    it('keeps every result when maxResultsInMemory is not set', async () => {
      const { transcriber: t, runFinalSlices } = createHistoryHarness()
      await t.start()
      await runFinalSlices(20)

      expect(t.getTranscriptionResults()).toHaveLength(20)
      await t.release()
    })

    // 20 / 500 / 2,880 slices ≈ 10 minutes / ~4 hours / 24 hours of 30-second slices.
    it.each([20, 500, 2880])(
      'retains only the newest maxResultsInMemory results across %i slices',
      async (sliceCount) => {
        const { transcriber: t, runFinalSlices } = createHistoryHarness({
          maxResultsInMemory: 5,
        })
        await t.start()
        await runFinalSlices(sliceCount)

        const results = t.getTranscriptionResults()
        expect(results).toHaveLength(5)
        expect(results.map((r) => r.slice.index)).toEqual(
          [5, 4, 3, 2, 1].map((back) => sliceCount - back),
        )
        expect(results.map((r) => r.transcribeEvent.data?.result)).toEqual(
          [5, 4, 3, 2, 1].map((back) => `slice ${sliceCount - back}`),
        )
        await t.release()
      },
      30000,
    )

    it('keeps a realtime update of a retained slice without growing the window', async () => {
      const { transcriber: t, runFinalSlices } = createHistoryHarness({
        maxResultsInMemory: 3,
      })
      await t.start()
      await runFinalSlices(6)

      // A late transcription for a retained slice replaces it in place.
      t['transcriptionQueue'].push({ sliceIndex: 5, audioData: createAudioData(3200) })
      await t['processTranscriptionQueue']()

      const results = t.getTranscriptionResults()
      expect(results.map((r) => r.slice.index)).toEqual([3, 4, 5])
      expect(results[2]?.transcribeEvent.data?.result).toBe('slice 6')
      await t.release()
    })

    it('bounds the previous-slice prompt to maxPromptSlices', async () => {
      const { transcriber: t, runFinalSlices, lastPrompt } = createHistoryHarness({
        promptPreviousSlices: true,
        initialPrompt: 'Init',
        maxPromptSlices: 2,
      })
      await t.start()
      await runFinalSlices(10)

      expect(lastPrompt()).toBe('Init slice 7 slice 8')
      await t.release()
    })

    it.each([20, 500, 2880])(
      'keeps the prompt size flat across %i slices when maxPromptSlices is set',
      async (sliceCount) => {
        const { transcriber: t, runFinalSlices, lastPrompt } = createHistoryHarness({
          promptPreviousSlices: true,
          maxPromptSlices: 3,
          maxResultsInMemory: 5,
        })
        await t.start()
        await runFinalSlices(sliceCount)

        expect(lastPrompt()).toBe(
          `slice ${sliceCount - 4} slice ${sliceCount - 3} slice ${sliceCount - 2}`,
        )
        await t.release()
      },
      30000,
    )

    it('falls back to the retained window for the prompt when maxPromptSlices is not set', async () => {
      const { transcriber: t, runFinalSlices, lastPrompt } = createHistoryHarness({
        promptPreviousSlices: true,
        maxResultsInMemory: 2,
      })
      await t.start()
      await runFinalSlices(10)

      // Only slices 7 and 8 were still retained when slice 9 was transcribed.
      expect(lastPrompt()).toBe('slice 7 slice 8')
      await t.release()
    })

    it('drops VAD events for slices that are no longer in memory', async () => {
      await transcriber.start()

      for (let i = 0; i < 10; i += 1) {
        transcriber['emitVadEvent']('speech_start', 1)
        // eslint-disable-next-line no-await-in-loop
        await transcriber.nextSlice()
      }

      expect(transcriber['vadEvents'].size).toBeLessThanOrEqual(3)
      expect(Math.min(...transcriber['vadEvents'].keys())).toBe(7)
    })
  })

  // https://github.com/mybigday/whisper.rn/issues/330
  // Without VAD, `nextSlice()` (which marks a slice `isFinal` and fires
  // `onSliceTranscriptionStabilized`) used to be invoked only by VAD's speech_end handler or at
  // stream end - a no-VAD session got zero live/incremental stabilized updates, and at most one
  // right at the very end of the stream. These tests drive audio through the real
  // `handleAudioData` -> `processAudioChunk` path (no manual `nextSlice()` calls) to prove the
  // fix delivers live stabilized callbacks as each slice crosses its `audioSliceSec` duration.
  describe('no-VAD stabilization (issue #330)', () => {
    const createNoVadHarness = (options: Record<string, unknown> = {}) => {
      let sliceCounter = 0
      const whisperContext: any = {
        transcribeData: jest.fn(() => {
          const text = `slice ${sliceCounter}`
          sliceCounter += 1
          return {
            stop: jest.fn(),
            promise: Promise.resolve({
              isAborted: false,
              result: text,
              language: 'en',
              segments: [{ text, t0: 0, t1: 1000 }],
            }),
          }
        }),
      }
      const audioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })
      audioStream['startStreaming'] = jest.fn()
      const onSliceTranscriptionStabilized = jest.fn()
      const noVadTranscriber = new RealtimeTranscriber(
        { whisperContext, audioStream },
        { audioSliceSec: 1, maxSlicesInMemory: 3, ...options },
        { onSliceTranscriptionStabilized },
      )

      // 3200 bytes = 0.1s of 16kHz/16-bit mono audio. 8 chunks = 0.8s = 80% of a 1s slice,
      // which is SliceManager's completion threshold.
      const sendChunks = async (count: number) => {
        for (let i = 0; i < count; i += 1) {
          audioStream.simulateDataChunk(createAudioData(3200))
          // Let the fire-and-forget processAudioChunk promise (and any transcription it
          // queues) settle before sending the next chunk.
          // eslint-disable-next-line no-await-in-loop
          await new Promise((resolve) => setTimeout(resolve, 0))
          // eslint-disable-next-line no-await-in-loop
          await noVadTranscriber['processingPromise']
        }
      }

      return { transcriber: noVadTranscriber, whisperContext, onSliceTranscriptionStabilized, sendChunks }
    }

    it('never fires a live stabilized callback before the fix (documents the bug)', async () => {
      // Sanity check against the un-fixed behavior: triggerTranscription(false) alone (what
      // processAudioChunk's no-VAD branch used to always call) never marks a slice final.
      const { transcriber: t, onSliceTranscriptionStabilized } = createNoVadHarness()
      await t.start()

      t['triggerTranscription'](false)
      await t['processingPromise']

      expect(onSliceTranscriptionStabilized).not.toHaveBeenCalled()
      await t.release()
    })

    it('fires a live stabilized callback once a slice crosses audioSliceSec, without VAD', async () => {
      const { transcriber: t, onSliceTranscriptionStabilized, sendChunks } = createNoVadHarness()
      await t.start()

      // 7 chunks (0.7s) stay under the 80%-of-1s completion threshold: no stabilization yet.
      await sendChunks(7)
      expect(onSliceTranscriptionStabilized).not.toHaveBeenCalled()

      // The 8th chunk (0.8s total) crosses the threshold and should rotate + finalize the slice.
      // (A draft transcription may already have fired for this slice once initRealtimeAfterMs
      // was reached, incrementing the mock's counter - what matters here is that the *final*,
      // slice-crossing transcription now fires the stabilized callback at all.)
      await sendChunks(1)
      expect(onSliceTranscriptionStabilized).toHaveBeenCalledTimes(1)
      expect(onSliceTranscriptionStabilized).toHaveBeenCalledWith(expect.stringMatching(/^slice \d+$/))

      await t.release()
    })

    it('keeps delivering live stabilized callbacks across multiple slices in one session', async () => {
      const { transcriber: t, onSliceTranscriptionStabilized, sendChunks } = createNoVadHarness()
      await t.start()

      // 24 chunks of 0.1s = 2.4s, i.e. ~2 completed 1s slices' worth of audio.
      await sendChunks(24)

      const texts = onSliceTranscriptionStabilized.mock.calls.map((call) => call[0])
      expect(texts.length).toBeGreaterThanOrEqual(2)
      expect(texts).toEqual(texts.slice().sort())

      await t.release()
    })

    it('applies back-pressure: does not rotate to a new final slice while one is still in flight', async () => {
      // A slow transcription (never resolves during the test) must not stop later audio from
      // being accepted, nor cause unbounded queue growth - the current slice should simply keep
      // absorbing audio until the in-flight final finishes.
      let resolveFirst: (() => void) | undefined
      const whisperContext: any = {
        transcribeData: jest.fn(() => ({
          stop: jest.fn(),
          promise: new Promise((resolve) => {
            resolveFirst = () =>
              resolve({ isAborted: false, result: 'slow slice', segments: [] })
          }),
        })),
      }
      const audioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })
      audioStream['startStreaming'] = jest.fn()
      const onSliceTranscriptionStabilized = jest.fn()
      const t = new RealtimeTranscriber(
        { whisperContext, audioStream },
        { audioSliceSec: 1, maxSlicesInMemory: 3 },
        { onSliceTranscriptionStabilized },
      )
      await t.start()

      // Cross the 80% threshold once: a final transcription is now queued/in-flight and will
      // not resolve until resolveFirst() is called below.
      for (let i = 0; i < 8; i += 1) {
        audioStream.simulateDataChunk(createAudioData(3200))
        // eslint-disable-next-line no-await-in-loop
        await new Promise((resolve) => setTimeout(resolve, 0))
      }
      expect(t['isTranscribing']).toBe(true)
      expect(t['transcriptionQueue']).toHaveLength(0) // already shifted into processTranscription

      // Send a lot more audio while the first final is still in flight. None of this should
      // queue a second final (back-pressure), so the queue never grows unbounded.
      for (let i = 0; i < 20; i += 1) {
        audioStream.simulateDataChunk(createAudioData(3200))
        // eslint-disable-next-line no-await-in-loop
        await new Promise((resolve) => setTimeout(resolve, 0))
      }
      expect(onSliceTranscriptionStabilized).not.toHaveBeenCalled()
      expect(t['transcriptionQueue'].length).toBeLessThanOrEqual(1)

      // Let the slow transcription finish; the next slice can now rotate again.
      resolveFirst?.()
      await t['processingPromise']

      await t.release()
    })
  })

  describe('error handling', () => {
    it('should handle audio stream errors', async () => {
      await transcriber.start()

      mockAudioStream.simulateError('Audio stream error')

      expect(mockCallbacks.onError).toHaveBeenCalledWith('Audio stream error')
    })

    it('should handle start errors', async () => {
      const errorStream = new JestAudioStreamAdapter({ simulateErrors: true })
      const errorTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          audioStream: errorStream,
        },
        {},
        mockCallbacks
      )

      await expect(errorTranscriber.start()).rejects.toThrow()
      expect(mockCallbacks.onStatusChange).toHaveBeenCalledWith(false)

      await errorTranscriber.release()
    })

    it('should handle stop errors gracefully', async () => {
      // Create a fresh audio stream for this test to avoid cleanup issues
      const testAudioStream = new JestAudioStreamAdapter({
        chunkSize: 3200,
        chunkInterval: 100,
        generateSilence: false,
      })

      const testTranscriber = new RealtimeTranscriber(
        {
          whisperContext: mockWhisperContext,
          vadContext: realVadContext,
          audioStream: testAudioStream,
          fs: mockFs,
        },
        {
          audioSliceSec: 2,
          audioMinSec: 0.5,
          maxSlicesInMemory: 3,
        },
        mockCallbacks
      )

      await testTranscriber.start()

      // Mock stop to throw error
      const stopSpy = jest.spyOn(testAudioStream, 'stop')
      stopSpy.mockImplementation(async () => {
        throw new Error('Stop error')
      })

      await expect(testTranscriber.stop()).resolves.not.toThrow()
      expect(mockCallbacks.onError).toHaveBeenCalledWith(
        expect.stringContaining('Stop error')
      )

      // Clean up properly
      stopSpy.mockRestore()
      await testTranscriber.release()
    })
  })

  describe('resource cleanup', () => {
    it('should release all resources', async () => {
      await transcriber.start()

      const audioData = new Uint8Array(1000)
      audioData.fill(1)
      mockAudioStream.simulateDataChunk(audioData)

      await transcriber.release()

      expect(transcriber.getStatistics().isActive).toBe(false)
      expect(mockAudioStream.isRecording()).toBe(false)
    })

    it('should handle release when not started', async () => {
      await expect(transcriber.release()).resolves.not.toThrow()
    })

    it('should reset state on release', async () => {
      await transcriber.start()

      const audioData = new Uint8Array(1000)
      audioData.fill(1)
      mockAudioStream.simulateDataChunk(audioData)

      await transcriber.release()

      const stats = transcriber.getStatistics()
      expect(stats.isActive).toBe(false)
      expect(stats.isTranscribing).toBe(false)
    })
  })
})
