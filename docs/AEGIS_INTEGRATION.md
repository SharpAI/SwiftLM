# 🛡️ Aegis-AI Integration Guide

`SwiftLM` is designed to be a **completely transparent, drop-in replacement** for `llama-server` or any cloud VLM gateway within Aegis-AI, delivering dramatically faster zero-latency inference on Apple Silicon.

---

## 🚀 Quick Start for Aegis-AI

### 1. Download the Binary

Download the latest pre-built binary from the [Releases page](https://github.com/SharpAI/SwiftLM/releases) — no Xcode required:

```bash
# Extract and make executable
tar -xzf SwiftLM-*-macos-arm64.tar.gz
chmod +x SwiftLM
```

### 2. Point Aegis-AI at the Server

In your `~/.aegis-ai/llm-config.json`, set the base URL to the SwiftLM endpoint:

```json
{
  "provider": "local",
  "baseUrl": "http://127.0.0.1:5413/v1",
  "model": "mlx-community/Qwen2.5-7B-Instruct-4bit"
}
```

### 3. Launch the Sidecar

Aegis-AI should spin up `SwiftLM` as a managed subprocess:

```bash
/path/to/SwiftLM \
  --model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --host 127.0.0.1 \
  --port 5413
```

The server will emit a machine-readable JSON ready event on stdout when it is ready to accept connections:

```json
{"event":"ready","port":5413,"model":"mlx-community/Qwen2.5-7B-Instruct-4bit","engine":"mlx","vision":false}
```

Aegis-AI should **wait for this event** before routing any requests to the server.

The server also emits a machine-readable JSON `exiting` event on stdout
when it receives SIGTERM/SIGINT:

```json
{"event":"exiting","reason":"requested"}
```

`reason: "requested"` means *some* SIGTERM/SIGINT was delivered — it does
not distinguish who sent it. The common case is Aegis-AI calling `stop`,
but a manual `kill`/`pkill` or an external process manager produces the
identical event; don't treat `requested` as proof the daemon itself
initiated the shutdown.

This event is **best-effort, not guaranteed**: it's emitted from a signal
handler dispatched on the main queue, so if the main queue is busy (e.g.
mid-request) when the signal arrives, emission is delayed until the queue
frees up — it is not synchronous at signal-delivery time. A consumer that
times out waiting for it and force-kills the process should not treat the
absence of this event as proof the shutdown wasn't requested.

This is the first of what may grow into a small set of self-reported exit
reasons; consumers should ignore any `reason` value they don't recognize
rather than treat it as an error.

Beyond a clean SIGTERM/SIGINT shutdown, `run()` also wraps its startup and
model-load path in a single top-level `catch`: any error thrown before the
server is serving requests is self-reported the same way and then rethrown
(process exit status is unchanged). The `reason` is one of:

| `reason` | Meaning |
|---|---|
| `requested` | Clean shutdown — SIGTERM/SIGINT was delivered (see above). |
| `port_conflict` | `--port` is already bound by another process (`EADDRINUSE`). |
| `model_load_failed` | The main model, a `--draft-model`, an `--mtp-assistant-model`, the architecture probe, or the chat-template probe failed to load/parse — most commonly a bad model ID/path, a corrupt or incompatible checkpoint, or (for the template probe) a malformed `chat_template.jinja`. |
| `out_of_memory` | An allocation failure was identifiable from the thrown error. Most MLX/Metal allocation failures instead terminate the process directly (`fatalError`) without going through this path, so absence of this reason is not proof memory pressure wasn't the cause — see the crash log in that case. |
| `binary_error` | Any other error caught at the top level — the catch-all when a failure doesn't match one of the more specific reasons above. |

Every non-`requested` event also carries a `detail` field with a short,
human-readable description of the underlying error, e.g.:

```json
{"event":"exiting","reason":"port_conflict","detail":"bind(descriptor:ptr:bytes:) failed: Address already in use (errno: 48)"}
{"event":"exiting","reason":"model_load_failed","detail":"..."}
```

`detail` is diagnostic text for logs, not a stable machine-readable value —
consumers should match on `reason` only.

---

## 🧠 Running 122B+ MoE Models (Critical)

If you are running a Mixture of Experts (MoE) model — such as `Qwen3.5-122B-A10B` — you **must** pass the `--stream-experts true` flag.

```bash
/path/to/SwiftLM \
  --model mlx-community/Qwen3.5-122B-A10B-4bit \
  --host 127.0.0.1 \
  --port 5413 \
  --stream-experts true
```

> [!CAUTION]
> **Without `--stream-experts true` on MoE models**, macOS will suffer a `Data Abort` kernel-level memory mapping fault when it attempts to load >100GB of weight tensors into Unified Memory simultaneously. The entire machine will freeze and require a hard reboot.

### Why `--stream-experts` Works

MoE models like Qwen3.5-122B have 122B *total* parameters, but only ~10B are **active** on any single forward pass. `SwiftLM` exploits this sparsity:

- The 60GB+ of expert weight matrices are `mmap`'d directly from your NVMe SSD
- Only the **2-4 specific expert shards** selected by the router for the current token (~1.5MB each) are streamed into GPU RAM via a zero-copy DMA path
- The remaining experts stay on disk — never touching Unified Memory

The result: a 122B model running stably in ~21GB of RAM on a 64GB M5 Pro.

### Time-To-First-Token (TTFT) Expectations

Due to SSD streaming, TTFT is higher than a fully in-memory model. This is **expected and normal**:

| Prompt Length | Expected TTFT |
|---|---|
| Short (~100 tokens) | 5–15 seconds |
| Medium (~500 tokens) | 30–60 seconds |
| Long (1000+ tokens) | 1–3 minutes |

> [!TIP]
> **Aegis-AI Prompt Cache**: `SwiftLM` automatically caches the KV state for repeated system prompts. After the first request with a given system prompt, subsequent requests with the same system prompt will skip the expensive prefill phase and start streaming almost immediately.

---

## 📡 API Reference

`SwiftLM` is **fully OpenAI-compatible** — any client using the OpenAI SDK works without modification.

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Server health, GPU memory stats, active request count |
| `/v1/models` | `GET` | List loaded models (OpenAI format) |
| `/v1/chat/completions` | `POST` | Chat completions — streaming and non-streaming |
| `/v1/completions` | `POST` | Legacy text completions |
| `/v1/vision/capabilities` | `GET` | Segmentation availability and input limits |
| `/v1/vision/segment` | `POST` | Single-image segmentation from a SAM 2.1 pixel box or SAM 3 text prompt |
| `/v1/vision/track` | `POST` | SAM 3 mask propagation from a confirmed keyframe over an inclusive range |
| `/metrics` | `GET` | Prometheus-compatible metrics |

### SAM 2.1 for Datasets

Set `SWIFTLM_SAM2_MODEL_DIR` in the sidecar environment or pass `--sam2-model-dir <directory>` along with the usual launch options. The flag takes precedence. The directory holds the three `.mlpackage` bundles from the [pinned Apple SAM 2.1 Tiny FP16 release](https://huggingface.co/apple/coreml-sam2.1-tiny/tree/39ae0a8a83e5e6cd196e804bf7cccc5f8171f306). SwiftLM verifies the package files at first load.

After the ready event, query `/v1/vision/capabilities` at the sidecar's resolved address. Enable the Datasets action when `segmentation` includes `sam2.1-hiera-tiny` with `available: true`. Both routes use the existing Bearer API key when configured.

Send `application/json` to `/v1/vision/segment` with `frame_id`, `model: "sam2.1-hiera-tiny"`, `image: {mime_type, width, height, base64}` and `prompt: {type: "box", xyxy}`. `image` contains the upright original JPEG and its original dimensions. `xyxy` uses half-open coordinates in original-image pixels and can contain fractional values.

The response echoes the frame ID and original dimensions and identifies the backend and pinned model revision. `masks` contains one candidate with its half-open `bbox_xyxy`, `predicted_iou` and `mask: {mime_type, base64}`. The PNG is original-size, 8-bit grayscale with pixel values 0 and 255. An all-background mask returns an empty `masks` array. Aegis reviews, saves and exports any accepted annotation.

### SAM 3 text prompts for Datasets

Start the local `sam3-server` with `sam3-q4_0.ggml` and pass its loopback HTTP origin to SwiftLM using `--sam3-server-url` or `SWIFTLM_SAM3_SERVER_URL`. The [SwiftLM README](../README.md#sam-3-text-image-segmentation) lists the tested server and model revisions. For a configured backend, `GET /v1/vision/capabilities` includes `sam3` with `modes: ["image"]` and `prompt_types: ["text"]`. Aegis enables text prompts when `available` is true.

POST to `/v1/vision/segment` with `model: "sam3"`, the `frame_id`, and the same original JPEG fields as SAM 2.1. Set `prompt` to `{"type":"text","text":"mug"}`. The capability reports the image size and text limits. The request uses the usual SwiftLM Bearer API key when configured.

The response echoes the frame ID and original dimensions, with `backend: "sam3.cpp"` and `model_version: "sam3-q4_0"`. `masks` contains zero to eight candidates in descending detection score. Each candidate has a 1-based `candidate_id` scoped to this response, a `score`, a half-open `bbox_xyxy` in the original image, and `mask: {mime_type, base64}` for an original-size binary PNG. Aegis can show all returned candidates and let the reviewer choose one. An empty list means no candidate was found.

SwiftLM returns `429 segmentation_busy` while a SAM 3 request is running or the backend reports that all slots are busy. This can include a native inference that continued after the client canceled. `503 segmentation_unavailable` indicates an unavailable backend. `502 invalid_backend_response` indicates unrecognized backend data or a backend detection response over the size limit. The limit scales with the image's pixel count (room for 48 full-size masks), with a 64 MiB minimum.

### SAM 3 video tracking for Datasets

Use the same local `sam3-server` and SwiftLM launch options as for text segmentation. Enable video tracking when the `sam3` entry from `GET /v1/vision/capabilities` has `available: true` and `video_tracking.endpoint: "/v1/vision/track"`. The request uses the usual Bearer API key when configured.

Send JSON to `POST /v1/vision/track` with `model: "sam3"`, the application's `track_id`, inclusive `start_frame` and `end_frame`, and `keyframe: {frame_index, bbox_xyxy}`. The keyframe index must equal `start_frame`. The human-confirmed box uses half-open coordinates in original-image pixels and may include fractional values. Supply `frames` in order, with one `{frame_index, image: {mime_type, width, height, base64}}` per index in the range, including the keyframe. Every frame must be an upright original JPEG with the same dimensions. Frame indices are nonnegative.

The `video_tracking` capability reports `direction: "forward"`, up to 16 frames, 8 MiB of JPEG bytes and 4,194,304 pixels per frame, 16,777,216 total pixels, and a 32 MiB JSON body limit. A `track_id` must be nonempty and fit in 128 UTF-8 bytes.

The response echoes the application track ID, the requested interval, the model, `backend: "sam3.cpp"` and `model_version: "sam3-q4_0"`. Each item in `frames` has the original `frame_index`, `width`, `height` and a `status`.

| Status | Output | Review behavior |
|---|---|---|
| `confirmed_keyframe` | Human-confirmed `bbox_xyxy` | Keep the human annotation. |
| `needs_review` | Half-open original-pixel `bbox_xyxy` and `mask: {mime_type, base64}` | Show the original-size binary PNG for explicit review. |
| `not_detected` | Frame index and dimensions | Leave the frame for review. The target may need a new confirmed box. |

To recompute frames 8 through 11, send exactly frames 8–11 and the new confirmed box on frame 8 under the same application `track_id`. Each propagation request starts a fresh native tracker and uses the instance seeded by that box. A keyframe-only request to a configured SwiftLM service validates the JPEG and echoes the confirmed frame locally. Aegis owns the track ID and decides whether to apply any proposed frame changes within the interval. Keep the frames outside it and any saved annotations intact until the reviewer applies a change. Invalid input returns 400, requests beyond the limits return 413, and the SAM 3 busy and backend errors follow the text segmentation route above.

If the client disconnects, SwiftLM stops submitting frames and requests session cleanup. A native frame already in progress can finish while the server handles cleanup.

### Health Check

The `/health` endpoint returns detailed telemetry useful for Aegis-AI's system monitor:

```bash
curl http://127.0.0.1:5413/health
```

```json
{
  "status": "ok",
  "model": "mlx-community/Qwen3.5-122B-A10B-4bit",
  "memory": {
    "active_mb": 21272,
    "peak_mb": 23500,
    "cache_mb": 4096,
    "total_system_mb": 65536,
    "gpu_architecture": "Apple M5 Pro"
  },
  "stats": {
    "requests_total": 42,
    "requests_active": 1,
    "tokens_generated": 18500,
    "avg_tokens_per_sec": 3.2
  }
}
```

### Streaming Chat Completion

```bash
curl http://127.0.0.1:5413/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-community/Qwen3.5-122B-A10B-4bit",
    "stream": true,
    "messages": [
      {"role": "system", "content": "You are Aegis-AI, a local home security agent. Always respond in JSON."},
      {"role": "user", "content": "Is the person in this clip a delivery courier?"}
    ]
  }'
```

---

## ⚙️ Full CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--model` | *(required)* | HuggingFace model ID or absolute local path |
| `--port` | `5413` | Port to listen on |
| `--host` | `127.0.0.1` | Host interface to bind |
| `--max-tokens` | `2048` | Max generation tokens per request |
| `--ctx-size` | *model default* | KV cache context window size |
| `--temp` | `0.6` | Default sampling temperature (0 = greedy) |
| `--top-p` | `1.0` | Nucleus sampling threshold |
| `--stream-experts` | `false` | **Enable SSD streaming for MoE models** |
| `--thinking` | `false` | Enable reasoning/thinking mode (Qwen3 etc.) |
| `--vision` | `false` | Enable VLM mode for image inputs |
| `--parallel` | `1` | Number of concurrent request slots (minimum 1) |
| `--api-key` | *none* | Enable bearer token auth |
| `--cors` | *none* | Allowed CORS origin (`*` for all) |
| `--gpu-layers` | `auto` | Number of layers to run on GPU |
| `--mem-limit` | *system default* | Hard GPU memory cap in MB |
| `--prefill-size` | `512` | Prefill chunk size (lower if GPU watchdog triggers) |
| `--info` | `false` | Dry-run memory profiling report and exit |

---

## 🔍 Memory Behaviour Explained

On Apple Silicon, GPU and system RAM are the **same physical chips** (Unified Memory Architecture). `SwiftLM` uses a layered strategy to fit the largest possible models:

| Model Size vs. RAM | Strategy | Notes |
|---|---|---|
| Fits in RAM (<85%) | `full_gpu` | All layers on GPU, maximum speed |
| Slightly over RAM | `swap_assisted` | macOS swap used, 2-4× slowdown |
| 2-4× over RAM | `layer_partitioned` | GPU/CPU split, use `--gpu-layers` |
| MoE > 2× RAM | `ssd_stream` | Use `--stream-experts true` |

You can always inspect the computed memory plan before loading a model:

```bash
SwiftLM --model mlx-community/Qwen3.5-122B-A10B-4bit --info
```

---

## 📋 Requirements

- macOS 14.0+
- Apple Silicon (M1 / M2 / M3 / M4 / M5)
- Xcode Command Line Tools (for source builds only)

---

## 🔗 Resources

- [Main README](./README.md) — general usage and benchmarks
- [GitHub Releases](https://github.com/SharpAI/SwiftLM/releases) — pre-built binaries
- [mlx-swift](https://github.com/ml-explore/mlx-swift) — underlying MLX framework
