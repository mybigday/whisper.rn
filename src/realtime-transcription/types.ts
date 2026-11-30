import type {
  ParakeetTranscribeOptions,
  TranscribeOptions,
  TranscribeResult,
  VadOptions,
} from '../index'
import type { WavFileWriterFs } from '../utils/WavFileWriter'
import type { VadSegmentEndReason, ProbabilitySegmenter } from './StreamingVadSegmenter'
import type { StreamVadContextLike } from './StreamVad'
import type { LanguageLockOptions } from './LanguageLock'

// === Audio Stream Interfaces ===

export interface AudioStreamData {
  data: Uint8Array
  sampleRate: number
  channels: number
  timestamp: number
}

export interface AudioStreamConfig {
  sampleRate?: number
  channels?: number
  bitsPerSample?: number
  bufferSize?: number
  audioSource?: number
}

export interface AudioStreamInterface {
  initialize(config: AudioStreamConfig): Promise<void>
  start(): Promise<void>
  stop(): Promise<void>
  isRecording(): boolean
  onData(callback: (data: AudioStreamData) => void): void
  onError(callback: (error: string) => void): void
  onStatusChange(callback: (isRecording: boolean) => void): void
  onEnd?(callback: () => void): void
  release(): Promise<void>
}

// === Enhanced VAD Options ===

// Pre-defined VAD configurations for different use cases
/**
 * VAD Presets Overview:
 *
 *                            VAD Presets
 *                         /      |      \
 *                Conservative  Default  Sensitive
 *                /        |        |        \
 *        conservative  very-conservative  sensitive  very-sensitive
 *        (0.7 thresh)   (0.8 thresh)    (0.3 thresh) (0.2 thresh)
 *        500ms min      750ms min       100ms min    100ms min
 *        Clear speech   Very clear      Quiet env    Catches whispers
 *
 *                         Specialized Presets
 *                      /        |        \
 *                continuous   meeting    noisy
 *                (60s max)    (45s max)  (0.75 thresh)
 *                Lectures     Multi-spk   Strict for noise
 *
 * Key Parameters:
 * - threshold: 0.0-1.0 (lower = more sensitive)
 * - minSpeechDurationMs: Min duration to consider speech
 * - minSilenceDurationMs: Min silence before ending speech
 * - maxSpeechDurationS: Max continuous speech duration
 * - speechPadMs: Padding around detected speech
 */
export const VAD_PRESETS = {
  // Default - balanced performance
  default: {
    threshold: 0.5,
    minSpeechDurationMs: 250,
    minSilenceDurationMs: 100,
    maxSpeechDurationS: 30,
    speechPadMs: 30,
  },

  // Sensitive - good for quiet environments
  sensitive: {
    threshold: 0.3,
    minSpeechDurationMs: 100,
    minSilenceDurationMs: 50,
    maxSpeechDurationS: 15,
    speechPadMs: 50,
  },

  // Very sensitive - catches even quiet speech
  'very-sensitive': {
    threshold: 0.2,
    minSpeechDurationMs: 100,
    minSilenceDurationMs: 50,
    maxSpeechDurationS: 15,
    speechPadMs: 100,
  },

  // Conservative - avoids false positives
  conservative: {
    threshold: 0.7,
    minSpeechDurationMs: 500,
    minSilenceDurationMs: 200,
    maxSpeechDurationS: 25,
    speechPadMs: 20,
  },

  // Very conservative - only clear speech
  'very-conservative': {
    threshold: 0.8,
    minSpeechDurationMs: 750,
    minSilenceDurationMs: 300,
    maxSpeechDurationS: 20,
    speechPadMs: 10,
  },

  // Continuous speech - for presentations/lectures
  continuous: {
    threshold: 0.4,
    minSpeechDurationMs: 200,
    minSilenceDurationMs: 300,
    maxSpeechDurationS: 60, // Longer segments
    speechPadMs: 50,
  },

  // Meeting mode - handles multiple speakers
  meeting: {
    threshold: 0.45,
    minSpeechDurationMs: 300,
    minSilenceDurationMs: 150,
    maxSpeechDurationS: 45,
    speechPadMs: 75,
  },

  // Noisy environment - more strict thresholds
  noisy: {
    threshold: 0.75,
    minSpeechDurationMs: 400,
    minSilenceDurationMs: 100,
    maxSpeechDurationS: 25,
    speechPadMs: 40,
  },
}

export interface RealtimeVadEvent {
  type: 'speech_start' | 'speech_end' | 'speech_continue' | 'silence'
  timestamp: number
  lastSpeechDetectedTime: number
  confidence: number
  duration: number
  sliceIndex: number

  // Additional context
  analysis?: {
    averageAmplitude: number
    peakAmplitude: number
    spectralCentroid?: number
    zeroCrossingRate?: number
  }

  // Adaptive threshold info
  currentThreshold?: number
  environmentNoise?: number
}

/** Position of the audio passed to a speech start / continue callback */
export interface VadSpeechChunkInfo {
  /**
   * Stream sample of the first sample of `data`, counted from the start of the
   * pushed audio. Audio pushed after a `flush()` continues the count; only
   * `reset()` restarts it.
   */
  startSample: number
}

/** End of a speech segment */
export interface VadSpeechEndInfo {
  /**
   * Stream sample where the segment ends (exclusive), in the position space of
   * `VadSpeechChunkInfo.startSample`. It can lie before audio already passed
   * for the segment (a max-duration split going back to an earlier pause);
   * that audio is not part of this segment.
   */
  endSample: number
  reason: VadSegmentEndReason
  /** A max-duration split inside speech: the next segment starts at `endSample` */
  inSpeech?: boolean
  /**
   * For an in-speech split: audio already received from `endSample` on (it
   * comes again with the next segment), as right-hand context for the ending one
   */
  after?: Uint8Array
}

/** Why a slice was finalized: its VAD segment's end reason, or `manual` (`nextSlice()`) */
export type RealtimeSliceEndReason = VadSegmentEndReason | 'manual'

export interface RealtimeTranscribeEvent {
  type: 'start' | 'transcribe' | 'end' | 'error'
  sliceIndex: number
  data?: TranscribeResult
  isCapturing: boolean
  processTime: number
  recordingTime: number
  memoryUsage?: {
    slicesInMemory: number
    totalSamples: number
    estimatedMB: number
  }
  vadEvent?: RealtimeVadEvent
  /** Whether this is the final transcription of the slice (else a draft that a later one replaces) */
  isFinal?: boolean
  /**
   * Final transcriptions: why the slice ended. `max_duration` means the speech
   * went on: the text likely ends mid-sentence (Whisper may still end it with
   * a period). Undefined when a custom VAD context does not report it.
   */
  endReason?: RealtimeSliceEndReason
  /** Position of the slice's audio in the stream, in samples (`endSample` exclusive) */
  startSample?: number
  endSample?: number
}

export interface RealtimeOptions {
  /**
   * Segmentation options, merged over `vadPreset`. With a `vadContext` they
   * drive the speech segmentation; without one only `maxSpeechDurationS`
   * applies (continuous audio is cut into slices of at most that length).
   * `maxSpeechDurationS` bounds every slice and so the cost of each draft; it
   * must be finite (Default: the preset's, 30 s for `default`).
   */
  vadOptions?: VadOptions
  /** Preset for `vadOptions` (Default: 'default') */
  vadPreset?: keyof typeof VAD_PRESETS
  /**
   * Custom segmentation of the probabilities of a probability-source
   * `vadContext` (Default: `StreamingVadSegmenter`)
   */
  probabilitySegmenter?: ProbabilitySegmenter
  /** Maximum number of raw audio slices kept in memory. Default: 3. */
  maxSlicesInMemory?: number
  /**
   * Maximum number of per-slice transcription results (transcript + segments) retained for
   * `getTranscriptionResults()`. Older results are dropped oldest-first once the limit is
   * reached, which keeps long-running (24/7) sessions bounded. Default: unlimited.
   */
  maxResultsInMemory?: number

  /** Options for the selected Whisper or Parakeet context. */
  transcribeOptions?: TranscribeOptions | ParakeetTranscribeOptions
  /**
   * Overrides of `transcribeOptions` for drafts (the repeated passes while a
   * slice grows), e.g. `{ audioCtx: 'auto', maxTokens: 64, singleSegment: true,
   * temperatureInc: 0 }` to keep them cheap. Default: none.
   */
  draftTranscribeOptions?: Partial<TranscribeOptions> | Partial<ParakeetTranscribeOptions>

  /**
   * Whisper: drop result segments whose average token log probability
   * (`avgLogprob`) is below this, typically text hallucinated on noise or
   * silence. Pick it for your model and audio. Default: off.
   */
  minAvgLogprob?: number
  /**
   * Whisper, with `transcribeOptions.language` unset or 'auto': the language
   * is auto-detected (the lock asks for it, an unset language alone means
   * 'en'), kept once it was detected confidently a few times, and passed
   * explicitly from then on (see `LanguageLockOptions`). Default: off.
   */
  languageLock?: boolean | LanguageLockOptions
  /**
   * Whisper: audio, in ms, both slices keep beyond a split that falls inside
   * speech (a max-duration split without a pause). A word cut by the split is
   * then whole on one side; each word is kept on the side it starts in, by its
   * token times (DTW times when the context has `dtwAheadsPreset`, else token
   * timestamps). Final results of such slices are assembled from their tokens.
   * Default: 0 (off).
   */
  splitOverlapMs?: number

  /** Initial Whisper prompt. Ignored when using ParakeetContext. */
  initialPrompt?: string
  /** Add previous Whisper results to the next prompt. Ignored for Parakeet. Defaults to true. */
  promptPreviousSlices?: boolean
  /**
   * Maximum number of previous slice results appended to the prompt when
   * `promptPreviousSlices` is enabled (most recent slices win). Whisper only uses the last
   * ~224 prompt tokens anyway, so a small value avoids re-tokenizing an ever-growing prompt.
   * Default: unlimited (bounded only by `maxResultsInMemory`).
   */
  maxPromptSlices?: number

  // File settings (Only used if fs dependency is provided)
  audioOutputPath?: string

  // Audio stream configuration
  audioStreamConfig?: AudioStreamConfig

  // Logger settings
  logger?: (message: string) => void // default: noop - custom logger function

  /** Audio time between drafts of a slice, in ms (Default: 200) */
  realtimeProcessingPauseMs?: number
  /** Audio a slice needs before its first draft, in ms (Default: 200) */
  initRealtimeAfterMs?: number
}

export interface AudioSlice {
  index: number
  data: Uint8Array
  sampleCount: number
  startTime: number
  endTime: number
  isProcessed: boolean
  isReleased: boolean
}

export interface AudioSliceNoData extends Omit<AudioSlice, 'data'> { }

export interface MemoryUsage {
  slicesInMemory: number
  totalSamples: number
  estimatedMB: number
}

export interface RealtimeStatsEvent {
  timestamp: number
  type:
  | 'slice_processed'
  | 'vad_change'
  | 'memory_change'
  | 'status_change'
  data: {
    isActive: boolean
    isTranscribing: boolean
    vadEnabled: boolean
    audioStats: any
    vadStats: any
    sliceStats: any
  }
}

export interface RealtimeTranscriberCallbacks {
  onBeginTranscribe?: (sliceInfo: {
    audioData: Uint8Array
    sliceIndex: number
    duration: number
    vadEvent?: RealtimeVadEvent
    /** A final transcription (else a draft, which can be skipped to save work) */
    isFinal: boolean
  }) => Promise<boolean>
  onTranscribe?: (event: RealtimeTranscribeEvent) => void
  onBeginVad?: (sliceInfo: {
    audioData: Uint8Array
    sliceIndex: number
    duration: number
  }) => Promise<boolean>
  onVad?: (event: RealtimeVadEvent) => void
  onError?: (error: string) => void
  onStatusChange?: (isActive: boolean) => void
  onStatsUpdate?: (event: RealtimeStatsEvent) => void
  onSliceTranscriptionStabilized?: (text: string) => void
}

// === Context Interfaces ===

export type WhisperContextLike = {
  transcribeData: (
    data: ArrayBuffer,
    options: TranscribeOptions,
  ) => {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
}

export type ParakeetContextLike = {
  transcribeData: (
    data: ArrayBuffer,
    options: ParakeetTranscribeOptions,
  ) => {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
}

// VAD context interface
export type WhisperVadContextLike = {
  detectSpeechData: (
    data: ArrayBuffer,
    options: VadOptions,
  ) => Promise<Array<{ t0: number; t1: number }>>
}

/**
 * A segmenter: turns pushed audio into speech segments, reported as start /
 * continue / end events with the segment's audio. `StreamVad` and
 * `RingBufferVad` implement it; other VADs can too. The optional `info`
 * arguments (sample positions, end reason) let `RealtimeTranscriber` cut slices
 * exactly and report why they ended.
 */
export interface RealtimeSegmenterLike {
  // Push audio data to the VAD context
  processAudio(data: Uint8Array): void
  // Callback for when speech is detected. `info` (optional for implementers) locates the audio.
  onSpeechStart: (
    callback: (confidence: number, data: Uint8Array, info?: VadSpeechChunkInfo) => void,
  ) => void
  // Callback for when speech is detected and continues
  onSpeechContinue: (
    callback: (confidence: number, data: Uint8Array, info?: VadSpeechChunkInfo) => void,
  ) => void
  // Callback for when speech ends. With `info`, the transcriber cuts the slice at `info.endSample`.
  onSpeechEnd: (callback: (confidence: number, info?: VadSpeechEndInfo) => void) => void
  // Callback for when VAD encounters an error
  onError: (callback: (error: string) => void) => void
  // Update VAD options
  updateOptions(options: Partial<VadOptions>): void
  // Force flush remaining audio data in the VAD context
  flush(): Promise<void>
  // Reset the VAD context
  reset(): Promise<void>
  // Free native resources (called by RealtimeTranscriber.release)
  release?(): Promise<void>
}

/** @deprecated Renamed to `RealtimeSegmenterLike` */
export type RealtimeVadContextLike = RealtimeSegmenterLike

/**
 * Dependencies for realtime transcription. Provide exactly one transcription
 * context: `whisperContext` or `parakeetContext`.
 */
export type RealtimeTranscriberDependencies = {
  /**
   * The VAD, either of:
   * - a speech probability source (recommended): a `WhisperVadContext`
   *   (`initWhisperVad`) or any object with `hopSamples`, `sampleRate` and
   *   `createStream()` returning per-hop probabilities. The transcriber
   *   segments them (`RealtimeOptions.vadOptions` / `probabilitySegmenter`),
   *   splitting long speech back at earlier pauses;
   * - a segmenter (`RealtimeSegmenterLike`, e.g. `StreamVad` or the deprecated
   *   `RingBufferVad`) that reports speech segments itself. With sample
   *   positions in its callbacks the transcriber cuts slices exactly where its
   *   segments end; without them slices follow its events as they come.
   *
   * Without it, audio is sliced by duration only.
   */
  vadContext?: StreamVadContextLike | RealtimeSegmenterLike
  audioStream: AudioStreamInterface
  fs?: WavFileWriterFs
} &
    (
      | {
          /** Whisper context used for realtime transcription. */
          whisperContext: WhisperContextLike
          parakeetContext?: never
        }
      | {
          /** Parakeet context used for realtime transcription. */
          parakeetContext: ParakeetContextLike
          whisperContext?: never
        }
    )
