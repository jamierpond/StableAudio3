# StableAudio3

Stable Audio 3 text-to-audio inference on
[eacp](https://github.com/eyalamirmusic/eacp)'s GPU/ML stack.

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DEACP_UNITY_BUILD=OFF
cmake --build build
build/Apps/Sa3Cli/Sa3Cli --model small --prompt "lofi house loop" \
      --seconds 8 --seed 42 --output out.wav
```

Flags: `--model small|medium` (default `small`), `--checkpoint-dir` (loads
`model.safetensors` and `t5gemma-b-b-ul2/{tokenizer.json,model.safetensors}`
directly from a local directory without network access or `HF_TOKEN`), `--prompt`,
`--batch`, `--seconds`, `--secondsTotal` (the length the model is told, its
`seconds_total` conditioning; defaults to `--seconds`), `--seed` (a number, or
`random`, which prints the one it picked), `--samplerSteps` (default 8),
`--output`, `--output-dir` (places relative output files inside that directory,
creating parent directories as needed), and `--fetch-only`, which fetches the
model's checkpoints and exits. `just run <app>` builds and launches any desktop
target under `Apps/` (`just run Sa3Cli`, `just run Sa3Http`, `just run
Sa3Codec`), and `just create --prompt "lofi house loop" --batch 4 --output-dir
out` is shorthand for `Sa3Cli`. More `--samplerSteps` trades time for quality;
the medium model at 50 steps makes 30 s in about 10 s on an M5 Max.

## Sa3Codec

`Sa3Codec` runs the SAME-L codec on its own: WAV to latents as JSON, and back.

```bash
cmake --build build --target Sa3Codec
build/Apps/Sa3Codec/Sa3Codec encode in.wav -o encoded.json
build/Apps/Sa3Codec/Sa3Codec decode encoded.json -o decoded.wav
build/Apps/Sa3Codec/Sa3Codec interp a.json b.json -t 0.5 -o mix.json
```

Input is a 44.1 kHz WAV, 16, 24 or 32-bit PCM or 32-bit float, mono or stereo
(mono goes to both channels). Any other rate is an error: there is no
resampler. Output is 16-bit stereo at the input's length. The JSON holds
`codec` and `revision` (the checkpoint), `sampleRate`, `channels`,
`sampleCount`, `shape` (`[frames, 256]`, one frame per 4096 samples, the tail
zero-padded) and `latent`, one array per frame. It uses
`stabilityai/SAME-L`'s `model.safetensors`, fetched like the model checkpoints.

`interp` mixes two latent files frame by frame, `(1 - t) * a + t * b` (`t`
defaults to 0.5), over the shorter of the two; decode the result like any
other.

## Sa3Http

`Apps/Sa3Http` serves batched text-to-audio inference over HTTP, coalescing
concurrent requests up to `--max-batch-size` or `--max-wait-ms` on one GPU
worker.

```bash
just serve --port 8080 --model small --max-batch-size 8 --max-wait-ms 25
curl -sf http://127.0.0.1:8080/health
curl -sf http://127.0.0.1:8080/v1/generate \
      -H "Content-Type: application/json" \
      -d '{"prompt":"jungle drum and bass","batch":2,"seed":42,"seconds":4}' \
      --output clips.sa3w.gz
```

`Sa3Http` accepts `--port` (default 8080), `--bind loopback|any` (default
`loopback`), `--model small|medium` (default `small`), `--checkpoint-dir`
(loads checkpoints directly from a local directory without network access),
`--max-batch-size` (default 8), `--max-wait-ms` (default 25), `--max-queue-depth`
(default 64), `--samplerSteps` or `--sampler-steps` (default 8), and `--threads`
(default 0, sized automatically). `GET /health` and `GET /v1/health` return `ok`. `POST /generate` and `POST /v1/generate` accept a JSON object with `prompt` or
`prompts`, optional `batch`, `seconds` (default 8), `secondsTotal`, `seed` or
`seeds`, `samplerSteps`, and optional presigned `PUT` targets (`uploadUrl` for a
single clip, `uploadUrls` matching the clip count for batches, and
`uploadContentType`, default `audio/flac`), returning HTTP 400 on invalid input
and HTTP 503 when the batcher queue is full.

Without upload URLs, successful generation responds with `Content-Type:
application/x-sa3-wav-pack+gzip`, `X-Clip-Count`, and `X-Base-Seed`. The body
is an RFC 1952 gzip member whose uncompressed payload uses the little-endian
`SA3W` version 1 framing: 4-byte ASCII magic `"SA3W"`, `uint32` format version
(`1`), and `uint32` `clipCount`, followed by `clipCount` records each storing
`uint64` `seed`, `uint32` `sampleRate`, `uint32` `wavByteCount`, and
`wavByteCount` bytes of complete 16-bit stereo RIFF `WAVE` audio.

When `uploadUrl` or `uploadUrls` is set, `Sa3Http` encodes each clip as 16-bit
stereo FLAC, uploads it via HTTP `PUT` (retrying transport errors and 5xx
responses up to three times, returning HTTP 502 on failure), and responds with
`Content-Type: application/json`, `X-Clip-Count`, `X-Base-Seed`, and a JSON
receipt `{"clips":[{"seed":...,"sampleRate":44100,"flacBytes":...}]}`.

### Docker

The root `Dockerfile` builds a multi-stage Linux image for `Sa3Http` with
hardware Vulkan support (including `NVIDIA_DRIVER_CAPABILITIES` for NVIDIA GPUs)
and Mesa Lavapipe as a CPU Vulkan fallback. Mount a local checkpoint directory
at `/models/small` so weights can be updated without rebuilding the image:

```bash
docker build -t sa3-http .
docker run --rm -p 8080:8080 \
      -v "/path/to/small-checkpoints:/models/small:ro" \
      sa3-http
```

## eacp

eacp is fetched by CPM at configure time (`CMake/Findeacp.cmake`), from the
`develop` branch of `eyalamirmusic/eacp`. To build against a local eacp
checkout instead, pass `-DCPM_eacp_SOURCE=$HOME/eacp`:

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DEACP_UNITY_BUILD=OFF \
      -DCPM_eacp_SOURCE=$HOME/eacp
```

Use `$HOME`, not `~`: CMake does not expand `~`, and a quoted `~` silently
configures against a path that does not exist.

## Checkpoints

Fetched from Hugging Face on first run through `OnlineResource`, at pinned
commits (`Lib/sa3_checkpoints/Checkpoints.h`):

| `--model` | Repo | Revision | Size |
|---|---|---|---|
| `small` | `stabilityai/stable-audio-3-small-music` | `0fef1392…` | ~3.2 GB |
| `medium` | `stabilityai/stable-audio-3-medium` | `27b5a21b…` | ~9.7 GB |

From each: `model.safetensors`, `t5gemma-b-b-ul2/model.safetensors`,
`t5gemma-b-b-ul2/tokenizer.json`. The codec tests also read
`stabilityai/SAME-L` (`41acf79d…`, `model.safetensors`, ~3.4 GB, not gated),
which the app never fetches.

Both model repos are gated. Accept the terms on the repo page
(`https://huggingface.co/<repo>`) and provide a read token; it is read from
`HF_TOKEN`, then `$HF_HOME/token`, then `~/.cache/huggingface/token` (what
`huggingface-cli login` writes). Without one the fetch fails with HTTP 401.

Files land at
`~/Library/Application Support/StableAudio3/Resources/huggingface/<owner>--<name>/<revision>/<path in repo>`
(`SA3Checkpoints::directory(repo)`), each with a `.resource.json` sidecar.
A pinned commit never changes, so once a file is there the network is not
touched again.

## iOS

`Apps/Sa3iOS/` is a small app, `StableAudio3iOS`, that runs the small model on the
phone: type a prompt, tap Generate, and it samples 8 s at 8 steps, plays the
result and draws its waveform. While the model loads or works, the space the
waveform takes is a plain panel with a progress bar under it; the backdrop
renders only when what it shows changes, so it leaves the GPU to the model.

**Expert** under the prompt opens every knob the model has: sampler steps
(1-50), length (1-30 s), the length the model is told (its `seconds_total`
conditioning, 1-60 s, or the same as the length), and the seed, fixed or
random. The line under the status shows what the last generation used. There
is no guidance scale or negative prompt: the model is distilled and the
ping-pong sampler makes one conditioned DiT pass per step. Its schedule is a
fixed linear one from 1 to 0, with no `seconds_start` input. Only the small
model ships, so there is no model choice.

`SA3_AUTORUN` drives it without taps, as the simulator needs: it opens the
panel with the given values and generates once the model is loaded.

```bash
SIMCTL_CHILD_SA3_AUTORUN="steps=4 seed=7 seconds=6 told=4" \
      xcrun simctl launch --console-pty booted ai.tamber.stableaudio3
```

Keys are `steps`, `seed`, `seconds`, `told` and `random=1`. It is built only when
configuring for iOS; the CI flags are eacp's:

```bash
cmake -G Xcode -B build-ios-sim -DCMAKE_SYSTEM_NAME=iOS \
      -DCMAKE_OSX_SYSROOT=iphonesimulator -DCMAKE_OSX_ARCHITECTURES=arm64 \
      -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO -DEACP_UNITY_BUILD=OFF
cmake --build build-ios-sim --config Release --target StableAudio3iOS \
      -- -sdk iphonesimulator

xcrun simctl boot "iPhone 17 Pro"
xcrun simctl install booted \
      build-ios-sim/Apps/Sa3iOS/Release-iphonesimulator/StableAudio3iOS.app
xcrun simctl launch --console-pty booted ai.tamber.stableaudio3
```

The checkpoint ships inside the bundle, so the app is 3.2 GB. The build copies
the three files from this Mac's download cache into
`StableAudio3iOS.app/huggingface/stabilityai--stable-audio-3-small-music/<revision>/`,
the same layout as the cache, and `SA3Checkpoints::fetch` takes a file from the
app's resources before it fetches anything. Configure downloads any file the
cache is missing, with the same Hugging Face token the desktop app uses, or
point `SA3_SMALL_CHECKPOINT_DIR` at a copy. The copy is `cp -c`, an
APFS clone, so it costs no time or disk. Never commit the weights.

The app prints the process's `phys_footprint` (what jetsam judges) after each
stage and shows the latest under the status line.

## Tests

The SA3 test targets (`SA3Codec*`, `SA3DiT*`, `SA3Sampler*`,
`SA3TextEncoder*`) read checkpoints from the same place and never download.
Run the app once per model first; for the `SA3CodecSameL*` tests, put SAME-L's
`model.safetensors` in `SA3Checkpoints::directory(SA3Checkpoints::sameL)`.

They are registered with ctest (`ctest --test-dir build -R SA3`). A case whose
checkpoint is not cached prints `skipped: checkpoint not cached (<path>)` and
passes; the suites that need no
checkpoint (`SA3CodecFastTests`, `SA3CodecPatchedPretransformGoldenTests`,
`SA3DiTUnitTests`, `SA3SamplerFastTests`) run everywhere.
`EACP_REQUIRE_CHECKPOINTS=1` turns every skip into a failure, for a machine
that is meant to have them.

### In CI

`.github/workflows/sa3-goldens.yml` is the one lane that has checkpoints. On a
macOS runner it builds the app and its suites, fetches the small model's three
files (`Sa3Cli --model small --fetch-only`, the app's own fetch) into an
`actions/cache` entry keyed on `Lib/sa3_checkpoints/Checkpoints.h`, generates four seconds as a
check that the runner has a Metal device (the WAV is not compared: the
bit-exactness in `PERFORMANCE.md` is between commits on one machine, not across
GPUs), and runs every `SA3` case but the medium and SAME-L ones with
`EACP_REQUIRE_CHECKPOINTS=1`. To turn it on, a maintainer accepts the terms on
`stabilityai/stable-audio-3-small-music` with a Hugging Face account and adds
that account's read token as the repository secret `HF_TOKEN` (Settings →
Secrets and variables → Actions). Without the secret, as on a fork, the job is
skipped.
