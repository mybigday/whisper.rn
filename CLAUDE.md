# whisper.rn - Development Guidelines

## Project Overview

whisper.rn is a React Native binding for [whisper.cpp](https://github.com/ggerganov/whisper.cpp), enabling high-performance inference of OpenAI's Whisper automatic speech recognition (ASR) model on iOS and Android devices.

**Key Features:**
- Native speech-to-text transcription via whisper.cpp
- NVIDIA Parakeet TDT transcription with multilingual model support
- Voice Activity Detection (VAD) on [vad.cpp](https://github.com/mybigday/vad.cpp) (Silero / FireRedVAD), offline and stateful streaming
- Realtime transcription with auto-slicing and memory management
- Core ML support for iOS (encoder acceleration)
- Metal/GPU acceleration support
- JSI (JavaScript Interface) bindings for efficient ArrayBuffer transfers

## General

- Pay attention to code readability.
- Add comments appropriately, no need to explain the obvious.
- Apply first-principles thinking when appropriate.

## Development Commands

### Setup and Bootstrap
```bash
npm install                        # Install dependencies
npm run bootstrap                  # Setup example app deps + download example model assets
npm run sync:vendor                # Re-vendor vendor/whisper.cpp from vendor/VERSIONS + scripts/patches
```

### Code Quality
```bash
npm run typecheck                  # Type-check TypeScript files
npm run lint                       # Lint files with ESLint
npm run lint -- --fix              # Fix lint errors
npm test                           # Run Jest unit tests
```

### Build Commands
```bash
npm run build                      # Build TypeScript library with react-native-builder-bob

# Prebuilt native libraries (release assets, see "Prebuilt native libraries")
npm run build:ios-frameworks       # Build ios/rnwhisper.xcframework for iOS/tvOS
npm run build:android-libs         # Build android/src/main/jniLibs (librnwhisper*.so per ABI/variant)
./scripts/setup-hexagon-sdk.sh     # Install the Hexagon SDK (needed for the *_hexagon variant)
npm run build:hexagon-htp          # Build the Hexagon DSP-side libggml-htp-*.so into bin/ (Docker)
npm run download:native-artifacts  # Re-run the postinstall download (--force to re-download)

# Example app builds
npm run example run start          # Start Metro bundler for example app
npm run example run android        # Run example on Android
npm run example run ios            # Run example on iOS
npm run example run pods           # Install iOS pods for example

# Release builds for testing performance
npm run example run ios -- --mode Release
npm run example run android -- --mode release
```

### Documentation
```bash
npm run docgen                     # Generate API documentation with typedoc
```

### Release
```bash
npm run release                    # Publish new version with release-it
```

## Architecture

### Multi-Layer Architecture

whisper.rn has a 4-layer architecture:

1. **JavaScript/TypeScript Layer** (`src/`):
   - `index.ts`: Main API exports, `WhisperContext`, `ParakeetContext`, and `WhisperVadContext` classes
   - `NativeRNWhisper.ts`: TurboModule spec (New Architecture compatible)
   - `realtime-transcription/`: Enhanced realtime transcription framework
     - `RealtimeTranscriber.ts`: Main transcriber; `vadContext` is a speech probability source (`WhisperVadContext` or any `createStream()` source, recommended: segmented by the transcriber via `StreamVad`) or a segmenter (`RealtimeSegmenterLike`, e.g. `StreamVad` / `RingBufferVad`, used as is; positions in its callbacks are optional)
     - `StreamingVadSegmenter.ts` (probabilities -> segments, injectable as `ProbabilitySegmenter`) + `StreamVad.ts` (stream + segmenter -> speech events with audio and sample positions; used inside the transcriber). `RingBufferVad` is the deprecated windowed VAD
     - `ContinuousSpeechSource.ts` ("always speech" source without a VAD), `LanguageLock.ts`, `overlapAlignment.ts` (word assignment around in-speech splits)
     - `SliceManager.ts`: Audio slice memory management (growing slices, one per segment)
     - `adapters/`: Audio stream adapters (e.g., AudioPcmStreamAdapter)

2. **JSI Bindings** (`cpp/jsi/`):
   - `RNWhisperJSI.cpp/h`: High-performance JSI functions for ArrayBuffer operations
   - Direct memory transfer for audio data (bypasses JSON serialization)
   - Thread pool for async processing
   - Functions: `whisperTranscribeData`, `parakeetTranscribeData`, `whisperVadDetectSpeech`, `whisperVadStream{Create,Push,Flush,Reset,Release}`

3. **Native Modules** (`ios/`, `android/src/main/java/`):
   - **iOS**: `RNWhisper.mm`, `RNWhisperContext.mm`, `RNWhisperVadContext.mm`
   - **Android**: `RNWhisper.java`, `WhisperContext.java`, `WhisperVadContext.java`
   - React Native bridge methods for initialization, file transcription
   - Audio session management (iOS)
   - Realtime recording (deprecated, use RealtimeTranscriber instead)

4. **C++ Core** (`cpp/` + `vendor/`):
   - `cpp/` holds only whisper.rn's own code: `rn-whisper.cpp/h` (job management, transcription orchestration), `rn-whisper-log.h`, and `jsi/`
   - vad.cpp (VAD models, segmentation and its `vad-cpu` ggml backend) is vendored under `vendor/vad.cpp/`, built against the same ggml; its pin in `vendor/VERSIONS` must track the ggml whisper.cpp carries (vad-cpu uses ggml's internal backend headers). Patches in `scripts/patches/vad.cpp/`.
   - whisper.cpp is vendored under `vendor/whisper.cpp/` in its upstream layout (`include/`, `src/` with `whisper.cpp`, `parakeet.cpp` and `coreml/`, `ggml/{include,src}` with the CPU and Metal backends), pinned by `vendor/VERSIONS`, with whisper.rn changes kept as `-p1` patches in `scripts/patches/whisper.cpp/`. No git submodule, no symbol renaming. See `vendor/README.md`.
   - `vendor/whisper.cpp` is also consumed by whisper.node via upstream's CMake project, so it carries upstream's build files, `examples/common-whisper.*` (with `miniaudio.h`/`stb_vorbis.c`) and the BLAS/CUDA/Vulkan/WebGPU backends. whisper.rn's builds never compile those; `cmake/rnwhisper-sources.cmake` and `whisper-rn.podspec` filter them out (keep the two in sync).
   - `cmake/rnwhisper-sources.cmake` is the single source/include list every CMake build uses; `whisper-rn.podspec` mirrors it for CocoaPods

### Context Management

The library uses a context-based model:

- **WhisperContext**: Main transcription context, initialized with a GGML model file
  - Methods: `transcribe()`, `transcribeData()`, `transcribeRealtime()` (deprecated), `bench()`, `release()`
  - Supports file paths, base64 WAV, ArrayBuffer (via JSI), and asset URIs

- **ParakeetContext**: Parakeet TDT transcription context, initialized with a Parakeet GGUF model
  - Methods: `transcribe()`, `transcribeData()`, `release()`
  - Supports WAV file paths, base64 WAV, raw PCM16 ArrayBuffer data, and asset URIs

- **WhisperVadContext**: VAD context (vad.cpp), initialized with a speech model (whisper.cpp `ggml-silero-*.bin` or vad.cpp GGUF)
  - Methods: `detectSpeech()`, `detectSpeechData()` (offline), `createStream()` (stateful `WhisperVadStream`: `push`/`flush`/`reset`/`release`), `release()`
  - Always on the CPU (vad.cpp kernels); Android copies asset/resource models to a temp file because vad.cpp only loads from paths

All contexts maintain:
- `id`: Unique context identifier
- `gpu`: Whether GPU/Metal acceleration is active
- `reasonNoGPU`: Explanation if GPU is not available

### JSI Installation

JSI bindings are lazily installed on first use:
- Called automatically by `initWhisper()`, `initParakeet()`, and `initWhisperVad()`
- Installs global functions including `whisperTranscribeData`, `parakeetTranscribeData`, and `whisperVadDetectSpeech`
- These functions are then captured and removed from global scope

### Realtime Transcription Architecture

The modern `RealtimeTranscriber` (in `src/realtime-transcription/`) provides:

1. **SliceManager**: one growing slice per speech segment, only the newest `maxSlicesInMemory` (default 3) keep audio. There is no fixed slice length any more (`audioSliceSec` is gone): the segmenter's `maxSpeechDurationS` bounds slices and must stay finite
   - Provides memory usage stats

2. **Segmentation** (inside the transcriber):
   - One native VAD stream per session: each chunk is pushed once, one probability per hop (32 ms for Silero); without a VAD, `ContinuousSpeechSource` (always speech) so only the max duration cuts
   - `StreamingVadSegmenter` is the incremental form of silero-vad's offline segmentation (parity-tested against vad.cpp's `vad_segments_from_probs`, fixtures generated by `__fixtures__/gen-vad-segments-max-split.cpp`). Max-duration splits go back to the longest earlier pause > 98 ms (as offline), else the quietest low-probability frame in the segment's second half (`splitAtDip`)
   - A split back moves the end (and the next start) into audio already handed out: `StreamVad` keeps the open segment's audio and re-sends; the transcriber cuts the slice at `endSample` and trims re-sent audio already in a final (`committedUntil`), so no audio is in two finals
   - Positions are stream samples, not wall-clock time (drafts are throttled by audio time too), so replays are deterministic

3. **Queue-based Processing**:
   - One transcription at a time; finals go before drafts, only the newest draft waits, and a running draft is aborted (and its result dropped) for a final
   - `draftTranscribeOptions` override `transcribeOptions` for drafts; `onBeginTranscribe` (called before inference, with `isFinal`) can skip work
   - `stop()` flushes: open speech gets a final (`endReason: 'end_of_stream'`)
   - Events: `isFinal`, `endReason` (`pause` / `max_duration` / `end_of_stream` / `manual`), `startSample` / `endSample`
   - Whisper-only: `minAvgLogprob` filter, `languageLock`, `splitOverlapMs` (overlap audio around in-speech splits, words kept by token time)

4. **Prompt Chaining**:
   - Optional initial prompt
   - Can chain previous slice results as context (not across an in-speech split: that slice gets no history, `promptAcrossSplit` in `RealtimeTranscriber.ts`; nor repetition loops)
   - Improves continuity in long transcriptions

5. **Audio Stream Adapters**:
   - Interface-based design for different audio sources
   - Built-in: `AudioPcmStreamAdapter` (uses @fugood/react-native-audio-pcm-stream)
   - Custom adapters can be implemented

### iOS-Specific Features

**Pre-built Framework**:
- By default, uses `ios/rnwhisper.xcframework` (pre-built, downloaded by postinstall from the GitHub release; see "Prebuilt native libraries")
- Set `RNWHISPER_BUILD_FROM_SOURCE=1` in Podfile to build from source
- Framework includes Metal shaders (`.metallib`)

**Core ML Support**:
- Accelerates encoder on iOS 15.0+
- Model files: `.mlmodelc` directories (model.mil, coremldata.bin, weights/weight.bin)
- Must be co-located with GGML model (e.g., `ggml-tiny.en.bin` → `ggml-tiny.en-encoder.mlmodelc/`)
- Set `useCoreMLIos: false` to disable even if files exist

**Build Flags**:
- `RNWHISPER_DISABLE_COREML=1`: Disable Core ML compilation
- `RNWHISPER_DISABLE_METAL=1`: Disable Metal GPU acceleration

### Android-Specific Features

**JNI Bridge**: `android/src/main/jni.cpp` connects Java to C++ whisper core

**Two-layer native build** (`android/src/main/CMakeLists.txt`):
- Core `librnwhisper<variant>.so` (whisper.cpp + ggml + `cpp/rn-whisper.cpp`, no RN dependency), built by `android/src/main/rnwhisper/CMakeLists.txt`. Prebuilt by default: `scripts/build-android.sh` -> `android/src/main/jniLibs/`, shipped as a GitHub release asset and downloaded by postinstall. Compiled with hidden visibility; only the `WHISPER_API`/`GGML_API`/`PARAKEET_API`/`RNWHISPER_API` surface is exported.
- Wrapper `librnwhisper_jni<variant>.so` (`jni.cpp` + `cpp/jsi/RNWhisperJSI.cpp`), always compiled by the consumer's Gradle build because it links the app's React Native (fbjni/jsi prefab). It links the matching core by SONAME; `RNWhisper.java` loads the wrapper and the dynamic linker pulls the core in.
- `rnwhisperBuildFromSource=true` (gradle property) builds the core as a subdirectory instead of using jniLibs; `rnwhisperVariants=a,b` narrows the variants. The example app's `gradle.properties` sets from-source; CI passes `-PrnwhisperBuildFromSource=false` to exercise the prebuilt path.
- Variant list lives once in `android/src/main/cmake/rnwhisper-build-options.cmake` (shared by both CMake entry points).
- Only the two CPU backends (ggml-cpu, vad.cpp's vad-cpu) and the sources that read a per-variant macro (`RNWHISPER_VARIANT_MACROS`, e.g. `GGML_USE_HEXAGON`) are compiled per variant; everything else is compiled once per ABI and linked into all of them (`android/src/main/rnwhisper/CMakeLists.txt`). armeabi-v7a is the exception: its variant flag selects the FPU, so everything stays per variant there. The variants link one after another and share a ThinLTO cache (`RNWHISPER_THINLTO_CACHE_DIR` moves it out of the build tree). A shared source that would see a per-variant macro through a header fails to compile ("poisoned identifier"); move it to `RNWHISPER_VARIANT_SOURCES`.

**Build Configuration**:
- NDK version 24.0.8215888+ recommended for Apple Silicon Macs
- Supports 16KB page sizes (Android 15+)
- Proguard rule required: `-keep class com.rnwhisper.** { *; }`

**Hexagon (NPU)**: the `rnwhisper_v8fp16_va_2_hexagon` variant needs the Hexagon SDK on the build host (`scripts/setup-hexagon-sdk.sh`; `--headers-only` keeps just the headers that build includes, which is what CI caches) plus the FastRPC stub and DSP-side `bin/arm64-v8a/libggml-htp-*.so` from `scripts/build-hexagon-htp.sh` (Docker). The prebuilt jniLibs include the variant; `bin/` ships inside the npm package and `android/build.gradle` syncs it into the host app's assets.

## File Patterns and Conventions

### Code Organization
- **TypeScript**: `src/` (library), `example/src/` (example app)
- **Native iOS**: `ios/*.{h,m,mm}` (Objective-C/C++)
- **Native Android**: `android/src/main/java/com/rnwhisper/*.java`
- **C++ Core**: `cpp/*.{cpp,h}`
- **JSI Bindings**: `cpp/jsi/*.{cpp,h}`
- **Native artifact download**: `install/*.js` + `install/native-artifacts.json`
- **Tests**: `src/**/__tests__/*.test.ts`

### Naming Conventions
- Classes: PascalCase (`WhisperContext`, `RealtimeTranscriber`)
- Files: kebab-case for configs, PascalCase for classes
- Native modules: RNWhisper prefix (iOS/Android)
- C++ namespace: `rnwhisper`
- ggml/whisper.cpp symbols keep their upstream names (`ggml_*`, `whisper_*`); the vendored sources are not renamed. Coexistence with other ggml-based libraries (e.g. llama.rn) relies on each library being its own dynamic image (two-level namespace on Apple, `RTLD_LOCAL` plus `-Bsymbolic` on Android). The Objective-C `GGMLMetalClass` is process-global, so it is renamed per library with `-DGGMLMetalClass=RNWhisperGGMLMetalClass`.

### Commit Messages
Follow [Conventional Commits](https://www.conventionalcommits.org/):
- `feat:` new features
- `fix:` bug fixes
- `refactor:` code refactoring
- `docs:` documentation
- `test:` tests
- `chore:` tooling/build changes

## Important Implementation Details

### Audio Format Requirements
- Sample rate: 16kHz (whisper requirement)
- Channels: Mono (1 channel)
- Format: 16-bit PCM
- Input: WAV files, base64 WAV, or raw PCM data (base64 or ArrayBuffer)

### Memory Management
- Contexts must be explicitly released: `context.release()` or `releaseAllWhisper()`
- Realtime transcription: Use `maxSlicesInMemory` to control buffer size
- Large models (medium/large) on iOS: Enable Extended Virtual Addressing entitlement

### Performance Optimization
- Use quantized models (q8, q5) to reduce size and improve speed on mobile
- Default thread count: 2 for 4-core devices, 4 for more cores
- Test in Release mode for accurate performance measurement
- GPU/Metal acceleration: Set `useGpu: true` (enabled by default)

### Asset Handling
- Use `require()` for bundled models/audio
- Add `.bin` and `.mil` to Metro config `assetExts`
- Max file size: 2GB (RN packager limitation)
- Alternative: Download models at runtime

### Deprecated APIs
- `transcribeRealtime()`: Use `RealtimeTranscriber` instead
  - Old API still works but lacks VAD auto-slicing and better memory management

## Platform-Specific Notes

### iOS
- Minimum iOS: 11.0, tvOS: 11.0
- Metal acceleration: iOS/tvOS only
- Audio Session management: Use `AudioSessionIos` utilities or `audioSessionOnStartIos`/`audioSessionOnStopIos` options
- Microphone permission: Add `NSMicrophoneUsageDescription` to Info.plist (tvOS: microphone not supported)

### Android
- Microphone permission: `RECORD_AUDIO` in AndroidManifest.xml
- Use `PermissionsAndroid` to request runtime permission
- Supports both Old and New Architecture

### Expo
- Requires prebuild: `npx expo prebuild`
- Follow standard React Native library integration

## Testing

### Unit Tests
- Jest with React Native preset
- Mock available: `jest.mock('whisper.rn', () => require('whisper.rn/jest-mock'))`
- Run: `npm test`

### Example App
- Located in `example/`
- Uses tiny.en model and jfk.wav sample
- Demonstrates: Whisper and Parakeet transcription, VAD, realtime transcription
- Test realtime: Requires microphone permissions

## Build System

### Vendored sources (`scripts/sync-vendor.sh`)

1. Clones/fetches the whisper.cpp commit pinned in `vendor/VERSIONS` into `~/.cache/whisper.rn/`
2. Exports the subset whisper.rn builds into `vendor/whisper.cpp/`, unchanged and in upstream layout
3. Applies `scripts/patches/whisper.cpp/*.patch`
4. Regenerates `src/version.json` (whisper/ggml versions + commit; the builds pass them as `WHISPER_VERSION` / `PARAKEET_VERSION` / `GGML_VERSION` / `GGML_COMMIT` compile definitions)

Its output is committed. Run it after changing `vendor/VERSIONS` or a patch; running it on a clean tree must produce no diff.

### Patching whisper.cpp

1. Edit the vendored file in place, e.g. `vendor/whisper.cpp/src/whisper.cpp`
2. Regenerate its patch: `scripts/update-patch.sh src/whisper.cpp` writes `scripts/patches/whisper.cpp/whisper.cpp.patch` (optional second argument names the patch; a file upstream lacks becomes a file-creating patch; text above the first `---` line survives regeneration, use it to say why)
3. `npm run sync:vendor` must leave `git status` clean

### Prebuilt native libraries

Both platforms' heavy native code is prebuilt in the release workflow (`.github/workflows/release.yml`) and attached to the GitHub release; the npm package only carries the sources and `bin/` (Hexagon DSP libs):

- `whisper-rn-android-jni-libs.tar.gz` -> `android/src/main/jniLibs/` (`scripts/build-android.sh`, ubuntu runner with the Hexagon SDK + Docker HTP build)
- `whisper-rn-ios-xcframework.tar.gz` -> `ios/rnwhisper.xcframework/` (`scripts/build-ios.sh`, macOS runner)

`install/download-native-artifacts.js` (the package's `postinstall`, also `npx whisper-rn-download-artifacts`) downloads them from `<repository>/releases/download/v<version>/`, verifies the SHA-256 recorded in `install/native-artifacts.json` and writes a `.whisper-rn.sha256` marker so reinstalls are no-ops. The checksums are `null` in git; `install/write-native-artifacts-manifest.js` fills them in CI right before `npm publish`. A git checkout therefore never downloads anything and builds from source (`RNWHISPER_BUILD_FROM_SOURCE=1` for pods, `rnwhisperBuildFromSource=true` for Gradle, both set in the example app). `RNWHISPER_SKIP_POSTINSTALL=1` skips the download.

Release order matters: `npm run release` (release-it) tags and creates the GitHub release; the tag push runs the workflow, which builds Android, builds iOS, uploads both archives to that release, then publishes to npm. `workflow_dispatch` re-uploads assets to an existing release (optionally re-publishing).

### Bootstrap (`scripts/bootstrap.sh`)

Developer environment only; it never touches `vendor/`:

1. `example/` dependencies
2. Example model/audio assets into `example/assets/` (dummy models from `vendor/whisper.cpp/models/` when `CI=true`)

### iOS Framework Build Process
1. CMake generates Xcode project from `ios/CMakeLists.txt`
2. Builds for multiple targets: iOS device, iOS simulator, tvOS device, tvOS simulator
3. Creates universal `rnwhisper.xcframework` with all architectures
4. Includes Metal kernel sources (compiled at runtime) and the public C headers
5. Script: `scripts/build-ios.sh [slice...]` builds the named slices (`ios-simulator`, `ios-device`, `tvos-simulator`, `tvos-device`; all by default). CI builds them in two parallel jobs; the release workflow packages all four.

### TypeScript Build
- Uses `react-native-builder-bob`
- Outputs: CommonJS, ES Module, TypeScript definitions
- Output dir: `lib/`

### Android Build
- Gradle + CMake
- NDK builds JNI library
- Output: `librnwhisper.so`

## Key Dependencies

### Runtime
- `react-native`: Core framework
- `whisper.cpp`: C++ ASR engine (vendored at `vendor/whisper.cpp/`, see `vendor/README.md`)
- `safe-buffer`: Buffer polyfill

### Realtime Transcription
- `@fugood/react-native-audio-pcm-stream`: For `AudioPcmStreamAdapter`
- Filesystem module (e.g., `react-native-fs`): For WAV file writing

### Development
- `react-native-builder-bob`: TypeScript build
- `typedoc` + `typedoc-plugin-markdown`: API docs
- `@commitlint`, `lefthook`: Git hooks
- `release-it`: Publishing

## Troubleshooting Common Issues

### iOS Build Issues
- Clean derived data: `rm -rf ~/Library/Developer/Xcode/DerivedData`
- Clean build: `npm run clean && cd example/ios && pod install`
- Large models: Enable Extended Virtual Addressing entitlement

### Android Build Issues
- Unknown host CPU on Apple Silicon: Use NDK 24.0.8215888+
- See `docs/TROUBLESHOOTING.md` for more details

### Performance Issues
- Use Release mode for testing
- Choose appropriate model size for device
- Adjust `maxThreads` if needed
- Consider quantized models

## Related Documentation

- API Docs: `docs/API/`
- Tips & Tricks: `docs/TIPS.md`
- Troubleshooting: `docs/TROUBLESHOOTING.md`
- Contributing: `CONTRIBUTING.md`
- whisper.cpp upstream: https://github.com/ggerganov/whisper.cpp
