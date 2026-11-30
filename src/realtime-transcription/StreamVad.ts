import type { VadOptions } from '../index'
import type { RealtimeSegmenterLike, VadSpeechChunkInfo, VadSpeechEndInfo } from './types'
import { VAD_PRESETS } from './types'
import { StreamingVadSegmenter } from './StreamingVadSegmenter'
import type { ProbabilitySegmenter } from './StreamingVadSegmenter'

/** The part of `WhisperVadStream` StreamVad uses */
export type VadStreamLike = {
  push(audio: Uint8Array): Promise<number[]>
  flush(): Promise<number[]>
  reset(): Promise<void>
  release(): Promise<void>
}

/** The part of `WhisperVadContext` StreamVad uses */
export type StreamVadContextLike = {
  hopSamples: number
  sampleRate: number
  createStream(): Promise<VadStreamLike>
}

export type StreamVadOptions = {
  vadOptions?: VadOptions
  vadPreset?: keyof typeof VAD_PRESETS
  /**
   * Segmentation of the probabilities (Default: a `StreamingVadSegmenter` with
   * `vadOptions`). A custom one gets `vadOptions` through `setOptions`.
   */
  segmenter?: ProbabilitySegmenter
  logger?: (message: string) => void
}

const BYTES_PER_SAMPLE = 2

/** PCM16 audio addressed by absolute sample index, dropped from the front once no longer needed. */
class PcmQueue {
  private chunks: Uint8Array[] = []

  /** Absolute sample index of chunks[0][0] */
  private base = 0

  private total = 0

  get end(): number {
    return this.total
  }

  /** First sample still held */
  get start(): number {
    return this.base
  }

  append(data: Uint8Array): void {
    if (data.byteLength === 0) return
    this.chunks.push(data)
    this.total += data.byteLength / BYTES_PER_SAMPLE
  }

  /** Samples [from, to) that are still held */
  read(from: number, to: number): Uint8Array {
    const start = Math.max(from, this.base)
    const end = Math.min(to, this.total)
    if (end <= start) return new Uint8Array(0)
    const out = new Uint8Array((end - start) * BYTES_PER_SAMPLE)
    let chunkStart = this.base
    let offset = 0
    // `some` stops once the chunk holding `end` is copied
    this.chunks.some((chunk) => {
      const chunkEnd = chunkStart + chunk.byteLength / BYTES_PER_SAMPLE
      if (chunkEnd > start && chunkStart < end) {
        const a = Math.max(start, chunkStart) - chunkStart
        const b = Math.min(end, chunkEnd) - chunkStart
        out.set(chunk.subarray(a * BYTES_PER_SAMPLE, b * BYTES_PER_SAMPLE), offset)
        offset += (b - a) * BYTES_PER_SAMPLE
      }
      chunkStart = chunkEnd
      return chunkEnd >= end
    })
    return out
  }

  /** Mean square of samples [from, to); Infinity if they are no longer held */
  energy(from: number, to: number): number {
    // E.g. a limit set mid-segment (updateOptions) reaching into dropped audio
    if (from < this.base) return Infinity
    const data = this.read(from, to)
    const n = data.byteLength / BYTES_PER_SAMPLE
    if (n === 0) return 0
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength)
    let sum = 0
    for (let i = 0; i < n; i += 1) {
      const x = view.getInt16(i * BYTES_PER_SAMPLE, true) / 32768
      sum += x * x
    }
    return sum / n
  }

  /** Drop whole chunks that end at or before `sample` */
  dropBefore(sample: number): void {
    while (this.chunks.length > 0) {
      const first = this.chunks[0]!
      const firstEnd = this.base + first.byteLength / BYTES_PER_SAMPLE
      if (firstEnd > sample) break
      this.chunks.shift()
      this.base = firstEnd
    }
  }

  clear(): void {
    this.chunks = []
    this.base = 0
    this.total = 0
  }
}

/**
 * Stateful VAD for `RealtimeTranscriber`, on a `WhisperVadStream`.
 *
 * Every incoming chunk is pushed to the stream once; the model state carries
 * over, so there is one exact speech probability per hop (32 ms for Silero)
 * instead of re-running a window of recent audio. `StreamingVadSegmenter`
 * turns the probabilities into segments with `VadOptions`, and the speech
 * events carry the segment's audio:
 * - `onSpeechStart`: confirmed speech, with the audio from its padded start;
 * - `onSpeechContinue`: further audio of the segment, each sample once;
 * - `onSpeechEnd`: after the audio up to the padded end.
 *
 * Each callback also gets the position of its audio (`VadSpeechChunkInfo`,
 * `VadSpeechEndInfo`), counted in samples of the pushed audio, not wall-clock
 * time; audio after a `flush()` continues the count, `reset()` restarts it.
 * A segment longer than `maxSpeechDurationS` is split like offline, at
 * its longest earlier pause (or else at the least speech-like frame of the
 * last seconds), so the split usually lies in audio already handed out: the
 * end then reports `endSample` before the audio sent so far (the consumer
 * drops the rest), and the next segment's audio starts again from its own
 * padded start, repeating that audio.
 * Input: 16 kHz mono PCM16.
 */
export class StreamVad implements RealtimeSegmenterLike {
  private readonly vadContext: StreamVadContextLike

  private readonly segmenter: ProbabilitySegmenter

  private readonly audio = new PcmQueue()

  private readonly logger: (message: string) => void

  private vadOptions: VadOptions

  private stream: VadStreamLike | null = null

  /** The stream received a flush and must be reset before more audio */
  private streamEnded = false

  /**
   * Samples of the streams flushed before the current one. The model, the
   * segmenter and the audio queue count each stream from 0; reported
   * positions add this, so a session has one position space.
   */
  private streamOffset = 0

  private queue: Promise<void> = Promise.resolve()

  /** End of the audio already handed to the speech callbacks */
  private emittedUpTo = 0

  private speechOpen = false

  /** onSpeechStart is still due for the open segment */
  private startPending = false

  private lastProb = 0

  private speechStartCallback:
    | ((confidence: number, data: Uint8Array, info: VadSpeechChunkInfo) => void)
    | null = null

  private speechContinueCallback:
    | ((confidence: number, data: Uint8Array, info: VadSpeechChunkInfo) => void)
    | null = null

  private speechEndCallback: ((confidence: number, info: VadSpeechEndInfo) => void) | null = null

  private errorCallback: ((error: string) => void) | null = null

  constructor(vadContext: StreamVadContextLike, options: StreamVadOptions = {}) {
    this.vadContext = vadContext
    this.logger = options.logger || (() => {})
    const preset = options.vadPreset ? VAD_PRESETS[options.vadPreset] : VAD_PRESETS.default
    this.vadOptions = { ...preset, ...options.vadOptions }
    const frameEnergy = (from: number, to: number) => this.audio.energy(from, to)
    if (options.segmenter) {
      this.segmenter = options.segmenter
      this.segmenter.setOptions(this.vadOptions)
      this.segmenter.setFrameEnergy?.(frameEnergy)
    } else {
      this.segmenter = new StreamingVadSegmenter(
        this.vadOptions,
        vadContext.hopSamples,
        vadContext.sampleRate,
        { frameEnergy },
      )
    }
  }

  /** Current VAD options (preset merged with overrides) */
  get options(): VadOptions {
    return this.vadOptions
  }

  onSpeechStart(
    callback: (confidence: number, data: Uint8Array, info: VadSpeechChunkInfo) => void,
  ): void {
    this.speechStartCallback = callback
  }

  onSpeechContinue(
    callback: (confidence: number, data: Uint8Array, info: VadSpeechChunkInfo) => void,
  ): void {
    this.speechContinueCallback = callback
  }

  onSpeechEnd(callback: (confidence: number, info: VadSpeechEndInfo) => void): void {
    this.speechEndCallback = callback
  }

  onError(callback: (error: string) => void): void {
    this.errorCallback = callback
  }

  updateOptions(options: Partial<VadOptions>): void {
    this.vadOptions = { ...this.vadOptions, ...options }
    this.segmenter.setOptions(this.vadOptions)
  }

  processAudio(data: Uint8Array): void {
    // Copy: the caller may reuse its buffer
    const chunk = data.slice()
    this.enqueue(() => this.handleAudio(chunk))
  }

  /** End of audio: emits the remaining probabilities and closes open speech. */
  async flush(): Promise<void> {
    this.enqueue(() => this.handleFlush())
    await this.queue
  }

  /** Waits for queued audio, then starts over (model state included). */
  async reset(): Promise<void> {
    this.enqueue(async () => {
      if (this.stream) await this.stream.reset()
      this.streamEnded = false
      this.clearState()
      this.streamOffset = 0
    })
    await this.queue
  }

  /** Frees the native stream. */
  async release(): Promise<void> {
    this.enqueue(async () => {
      const { stream } = this
      this.stream = null
      this.clearState()
      this.streamOffset = 0
      if (stream) await stream.release()
    })
    await this.queue
  }

  private enqueue(task: () => Promise<void>): void {
    this.queue = this.queue.then(task).catch((error: any) => {
      this.log(`VAD error: ${error?.message || error}`)
      this.errorCallback?.(`VAD processing error: ${error?.message || error}`)
    })
  }

  private clearState(): void {
    this.segmenter.reset()
    this.audio.clear()
    this.emittedUpTo = 0
    this.speechOpen = false
    this.startPending = false
    this.lastProb = 0
  }

  private async ensureStream(): Promise<VadStreamLike> {
    if (!this.stream) {
      this.stream = await this.vadContext.createStream()
    } else if (this.streamEnded) {
      // Audio after a flush is a new stream, positioned after the ended one
      await this.stream.reset()
      const endedSamples = this.audio.end
      this.clearState()
      this.streamOffset += endedSamples
    }
    this.streamEnded = false
    return this.stream
  }

  private async handleAudio(chunk: Uint8Array): Promise<void> {
    const stream = await this.ensureStream()
    this.audio.append(chunk)
    const probs = await stream.push(chunk)
    this.consume(probs)
  }

  private async handleFlush(): Promise<void> {
    if (!this.stream || this.streamEnded) return
    const probs = await this.stream.flush()
    this.streamEnded = true
    if (probs.length > 0) this.lastProb = probs[probs.length - 1]!
    // The last hop may be partial: the segmenter needs the real length first
    this.apply(this.segmenter.flush(this.audio.end, probs))
    this.audio.dropBefore(this.audio.end)
  }

  private consume(probs: number[]): void {
    if (probs.length > 0) this.lastProb = probs[probs.length - 1]!
    this.apply(this.segmenter.push(probs))
    if (this.speechOpen) {
      this.emitUntil(this.segmenter.speechCertainUntil)
    }
    this.audio.dropBefore(
      // Audio handed out is done with only for the open segment, and unless a
      // split can go back into it. With no segment open it may be the padding
      // of the next one: what a segment that split back was given past its end.
      this.speechOpen && !this.segmenter.maySplitBack
        ? Math.max(this.emittedUpTo, this.segmenter.retainFrom)
        : this.segmenter.retainFrom,
    )
  }

  private apply(events: ReturnType<StreamingVadSegmenter['push']>): void {
    events.forEach((event) => {
      if (event.type === 'start') {
        this.speechOpen = true
        this.startPending = true
        this.lastProb = event.prob
        // Normally at or after the audio handed out; after a split back into
        // the previous segment, that audio is sent again for this one
        this.emittedUpTo = event.sample
        this.log(`speech start at ${this.streamOffset + event.sample}`)
      } else if (this.speechOpen) {
        this.emitUntil(event.sample)
        this.speechOpen = false
        this.startPending = false
        const endSample = Math.min(event.sample, this.audio.end)
        this.log(`speech end at ${this.streamOffset + endSample} (${event.reason})`)
        this.speechEndCallback?.(1 - event.prob, {
          endSample: this.streamOffset + endSample,
          reason: event.reason,
          // A chunk can reach past the cut: hand its audio along, so the ending
          // segment gets right-hand context however the audio was chunked
          ...(event.inSpeech
            ? { inSpeech: true, after: this.audio.read(endSample, this.audio.end) }
            : {}),
        })
      }
    })
  }

  private emitUntil(sample: number): void {
    const to = Math.min(sample, this.audio.end)
    const info = { startSample: this.streamOffset + Math.max(this.emittedUpTo, this.audio.start) }
    const data = this.audio.read(this.emittedUpTo, to)
    if (to > this.emittedUpTo) this.emittedUpTo = to
    if (this.startPending) {
      this.startPending = false
      this.speechStartCallback?.(this.lastProb, data, info)
    } else if (data.byteLength > 0) {
      this.speechContinueCallback?.(this.lastProb, data, info)
    }
  }

  private log(message: string) {
    this.logger(`[StreamVad] ${message}`)
  }
}
