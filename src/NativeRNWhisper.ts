import type { TurboModule } from 'react-native'
import { TurboModuleRegistry } from 'react-native'

// Common transcribe options
export type TranscribeOptions = {
  /** Spoken language (Default: 'auto' for auto-detect) */
  language?: string
  /** Translate from source language to english (Default: false) */
  translate?: boolean
  /** Number of threads to use during computation (Default: 2 for 4-core devices, 4 for more cores) */
  maxThreads?: number
  /** Number of processors to use for parallel processing with whisper_full_parallel (Default: 1 to use whisper_full) */
  nProcessors?: number
  /**
   * CPU affinity mask for the compute threads, as in llama.rn's cpu_mask: hex with an
   * optional 0x prefix, bit N = CPU N (e.g. '0xfc' for CPUs 2-7, '0xC0' for CPUs 6 and 7).
   * The job then runs on a ggml threadpool of maxThreads threads
   * placed on these CPUs. Android only: ignored on iOS, which has no thread affinity.
   * Not supported with nProcessors > 1. An invalid mask rejects the call.
   */
  cpu_mask?: string
  /** Strict CPU placement: one compute thread per CPU of cpu_mask, in order (Default: false). Requires cpu_mask. */
  cpu_strict?: boolean
  /** Maximum number of text context tokens to store */
  maxContext?: number
  /** Maximum segment length in characters */
  maxLen?: number
  /** Enable token-level timestamps */
  tokenTimestamps?: boolean
  /** Enable tinydiarize (requires a tdrz model) */
  tdrzEnable?: boolean
  /** Word timestamp probability threshold */
  wordThold?: number
  /** Time offset in milliseconds */
  offset?: number
  /** Duration of audio to process in milliseconds */
  duration?: number
  /**
   * Encoder audio context size (whisper.cpp `audio_ctx`). A smaller context
   * encodes less than the model's full 30 s window, which is faster for short
   * audio at some cost in accuracy.
   * - number: fixed size, a non-negative integer (0 = model default, the
   *   default). Must not exceed the model's audio context (1500 for stock models).
   * - 'auto': fit to the input length (after `offset`/`duration`), with ~2 s
   *   of headroom, aligned to 64, at least 256 and capped at the model's
   *   audio context.
   *
   * Ignored (full context, with a warning) while the Core ML encoder is
   * active on iOS, whose model has a fixed 30 s input.
   */
  audioCtx?: number | 'auto'
  /** Initial decoding temperature */
  temperature?: number
  /** Temperature fallback increment applied between decoding retries */
  temperatureInc?: number
  /** Beam size for beam search */
  beamSize?: number
  /** Number of best candidates to keep */
  bestOf?: number
  /** Maximum number of text tokens per segment, 0 for no limit (Default: 0). A cap proportional to the audio length stops repetition loops early. */
  maxTokens?: number
  /** No timestamp-based splits: one segment per 30-second decoding window, so longer audio still gives several (Default: false) */
  singleSegment?: boolean
  /**
   * A segment whose no-speech probability is above this, and whose average log
   * probability is below `logprobThold`, is treated as silence and skipped (Default: 0.6)
   */
  noSpeechThold?: number
  /** Retry with a higher temperature when the average log probability is below this (Default: -1) */
  logprobThold?: number
  /**
   * Retry with a higher temperature when a result longer than 32 tokens has a token
   * entropy below this, i.e. it repeats itself; higher catches more repetition, 0 turns the check off (Default: 2.4)
   */
  entropyThold?: number
  /** Suppress blank outputs at the beginning of sampling (Default: true) */
  suppressBlank?: boolean
  /** Suppress non-speech tokens such as [MUSIC] or ♪ (Default: false) */
  suppressNst?: boolean
  /** Initial Prompt */
  prompt?: string
}

export type TranscribeResult = {
  result: string
  language: string
  segments: Array<{
    text: string
    t0: number
    t1: number
  }>
  isAborted: boolean
}

export type CoreMLAsset = {
  uri: string
  filepath: string
}

export type NativeContextOptions = {
  filePath: string
  isBundleAsset: boolean
  useFlashAttn?: boolean
  useGpu?: boolean
  useCoreMLIos?: boolean
  downloadCoreMLAssets?: boolean
  coreMLAssets?: CoreMLAsset[]
}

export type NativeWhisperContext = {
  contextPtr: number
  contextId: number
  gpu: boolean
  reasonNoGPU: string
}

export type NativeParakeetContextOptions = {
  filePath: string
  isBundleAsset: boolean
  useGpu?: boolean
}

export type NativeParakeetContext = {
  contextId: number
  gpu: boolean
  reasonNoGPU: string
}

export type VadOptions = {
  /** Probability threshold to consider as speech (Default: 0.5) */
  threshold?: number
  /**
   * Probability below which audio counts as silence while in speech, the lower
   * edge of the hysteresis (Default: max(threshold - 0.15, 0.01))
   */
  negThreshold?: number
  /** Min duration for a valid speech segment in ms (Default: 250) */
  minSpeechDurationMs?: number
  /** Min silence duration to consider speech as ended in ms (Default: 100) */
  minSilenceDurationMs?: number
  /** Max duration of a speech segment before forcing a new segment in seconds (Default: no limit) */
  maxSpeechDurationS?: number
  /** Padding added before and after speech segments in ms (Default: 30) */
  speechPadMs?: number
  /**
   * @deprecated Ignored. It applied to whisper.cpp's windowed VAD; detection
   * now keeps the model state across the whole input, so nothing overlaps.
   */
  samplesOverlap?: number
}

export type NativeVadContextOptions = {
  filePath: string
  isBundleAsset: boolean
  useGpu?: boolean
  nThreads?: number
}

export type NativeWhisperVadContext = {
  contextId: number
  gpu: boolean
  reasonNoGPU: string
  /** Sample rate the model expects (16000) */
  sampleRate: number
  /** Samples between consecutive speech probabilities (512 for Silero) */
  hopSamples: number
  /** Model architecture, e.g. `silero` */
  arch: string
}

export type VadSegment = {
  t0: number
  t1: number
}

export interface Spec extends TurboModule {
  install(): Promise<boolean>
}

export default TurboModuleRegistry.get<Spec>('RNWhisper') as Spec
