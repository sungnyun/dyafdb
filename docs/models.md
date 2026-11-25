# Serving the models

Every model runs in its own process and its own Python environment. The
recorder is a separate, torch-free process that connects to two servers over
WebSocket and exchanges one 80 ms audio frame per tick.

```
  model server A  <--- ws --->  dyafdb record  <--- ws --->  model server B
   (GPU, env A)                  (CPU, core env)              (GPU, env B)
```

The model environments conflict with each other, so make one per model. Each
also needs this package (`pip install -e .` from the repository root), because
the server process imports `dyafdb`.

First fetch the model repositories:

```bash
bash scripts/setup_third_party.sh
```

Weights go under `models/` (ignored by git) unless you point the variables
below somewhere else. Licenses of code and weights are listed in
[third_party/README.md](../third_party/README.md).

| Key | Model | Protocol | GPUs for self-play |
|---|---|---|---|
| `pp` | PersonaPlex | `dyafdb.server` | 2 (two servers) |
| `mcpm` | MiniCPM-o 4.5 | `dyafdb.server` | 2 (two servers) |
| `raon` | Raon-SpeechChat-9B | Raon's own gateway | 2 (one gateway) |
| `lychee` | Lychee-FD | `dyafdb.server` | 1 (one server, two seats) |

The ports below are examples. Any free port works. Pick the GPU of a server
with `CUDA_VISIBLE_DEVICES`, not with `--device cuda:1`: PersonaPlex's loader
places the weights on the first visible GPU whatever index is given.

Our runs used 48 GB cards, one model per card. PersonaPlex also runs on 24 GB.
MiniCPM-o 4.5, Raon and Lychee-FD do not fit in 24 GB with the settings here.

## PersonaPlex

```bash
conda create -y -n personaplex python=3.10 && conda activate personaplex
pip install third_party/personaplex/moshi/.
pip install "torch>=2.2" huggingface_hub sphn
pip install -e .
```

The weights are gated. Accept the terms on the
[model card](https://huggingface.co/nvidia/personaplex-7b-v1), then either log
in (`huggingface-cli login`) and let the server download them, or download them
once and set `PERSONAPLEX_MODEL_DIR` to the folder.

```bash
CUDA_VISIBLE_DEVICES=0 python -m dyafdb.server --agent personaplex --port 8011
```

Voice is the released prompt `NATF0.pt`. Sampling follows PersonaPlex's
defaults (audio temperature 0.8, text temperature 0.7, top-k 250 and 25).

## MiniCPM-o 4.5

```bash
conda create -y -n minicpm python=3.10 && conda activate minicpm
pip install "torch==2.8.0" "transformers==4.51.0" librosa
# plus the audio and TTS packages the model card lists for omni inference
pip install -e .
huggingface-cli download openbmb/MiniCPM-o-4_5 --local-dir models/MiniCPM-o-4_5
```

```bash
CUDA_VISIBLE_DEVICES=1 python -m dyafdb.server --agent minicpm-o --port 8020
```

`MINICPMO_MODEL_DIR` overrides the folder. The model must be a local folder,
because the adapter reads the reference voice shipped inside it
(`assets/system_ref_audio.wav`).

The adapter drives the model's duplex interface (`model.as_duplex()`), which
decides once per 1 s chunk whether to speak. The role prompt is wrapped in a
short conversational framing, because the model reads a bare prompt aloud.

## Raon-SpeechChat-9B

Raon is served by its own worker and gateway, not by `dyafdb.server`.

```bash
conda create -y -n raon python=3.11 && conda activate raon
pip install -e "third_party/Raon-Speech[demo]"
pip install -r third_party/Raon-SpeechChat-Demo/requirements.txt
pip install -e .
```

Download the checkpoint and export it once to the bundle the worker loads
(about 15 to 30 minutes):

```bash
huggingface-cli download KRAFTON/Raon-SpeechChat-9B --local-dir models/raon-speechchat-9b
python -m raon.export --input_path models/raon-speechchat-9b \
    --output_path models/raon-sglang-bundle --dtype bfloat16
```

Start it (one session per GPU):

```bash
bash scripts/serve_raon.sh 2          # cross-play: one GPU
bash scripts/serve_raon.sh 2,3        # self-play: two GPUs, one gateway
```

The script waits until the gateway reports every worker healthy, then prints
the address (`ws://localhost:8082`).

Things to know:

- **Speaker embedding.** The worker computes its default speaker embedding with
  a speaker-encoder model it downloads on first start. If that download fails
  the worker still runs, with a different voice setup from the paper's. The
  script checks the worker log for
  `default speaker ready source=silence-fallback has_embeds=True` and stops if
  the line is missing.
- **No seed.** The gateway exposes no seed, so Raon conversations are not
  repeatable. Sampling follows Raon's duplex configuration (temperature 0.9,
  top-p 0.95, top-k 66).
- **Idle timeout.** The gateway closes a session that receives no audio for
  about 15 s. The recorder opens Raon's session last for this reason.
- **No CUDA toolkit.** SGLang's default attention backend compiles with `nvcc`.
  Without it, run `RAON_PATCH=1 bash scripts/setup_third_party.sh
  Raon-SpeechChat-Demo` and start with `RAON_ATTENTION_BACKEND=triton`.
- **Garbled audio.** In a share of sessions Raon's audio diverges from its own
  text. Run `python -m dyafdb qa` after recording (see the README).

## Lychee-FD

```bash
conda create -y -n lychee python=3.10 && conda activate lychee
pip install -r third_party/Lychee-FD/requirements.txt
pip install --no-build-isolation "flash-attn==2.8.2"
pip install -e .
huggingface-cli download HIT-TMG/Lychee-FD --include "lychee_full_duplex/*" \
    --local-dir models/Lychee-FD
huggingface-cli download stepfun-ai/Step-Audio-2-mini --include "token2wav/*" \
    --local-dir models/Lychee-FD
```

```bash
# cross-play: one seat
CUDA_VISIBLE_DEVICES=4 python -m dyafdb.server --agent lychee-fd --port 8041
# self-play: two seats that share the loaded weights, on one GPU
CUDA_VISIBLE_DEVICES=4 python -m dyafdb.server --agent lychee-fd --port 8041 --pair-port 8042
```

`LYCHEEFD_MODEL_DIR`, `LYCHEEFD_TOKEN2WAV_DIR` and `LYCHEEFD_REPO` override the
folders. `LYCHEEFD_PROMPT_WAV` sets the reference voice (default: the
`default_female.wav` shipped in the Lychee-FD repository). The adapter loads the
model with eager attention, as in our runs. `LYCHEEFD_ATTN` selects another
implementation. The model decides every 0.4 s, and its audio trails that decision by
about 1.1 s because the vocoder buffers. It is slower than real time. The
recorder waits for it, so timing in the recording stays correct and only wall
time grows.

Lychee-FD garbles its audio more often than Raon, most of all in self-play.
Run `python -m dyafdb qa` after recording.

## Recording a pairing

With two servers up:

```bash
# cross-play
python -m dyafdb record --a pp --b raon --tasks main --out runs/main \
    --a-url ws://localhost:8011 --b-url ws://localhost:8082

# self-play of a model served by dyafdb.server: two servers
python -m dyafdb record --a pp --b pp --tasks main --out runs/main \
    --a-url ws://localhost:8011 --b-url ws://localhost:8012

# Raon self-play: the same gateway for both seats
python -m dyafdb record --a raon --b raon --tasks main --out runs/main \
    --a-url ws://localhost:8082 --b-url ws://localhost:8082
```

A pairing of the main suite is 7 tasks x 20 scenarios x 4 cells x 3 repetitions
= 1,680 one-minute conversations for cross-play and 840 for self-play. Several
pairings can record into the same `--out` at once, as long as no two processes
share a server.

## Adding a model

1. Write an adapter: a subclass of `dyafdb.agent.FullDuplexAgent` with
   `start()`, `step(heard) -> StepOutput` (one 80 ms frame in, one out, at
   24 kHz) and `apply_config(system_prompt, voice, seed)`.
   `dyafdb/agents/personaplex.py` is the shortest real example.
2. Register it in `build_agent` in `dyafdb/server.py`.
3. Add a row to `MODELS` in `dyafdb/models.py`.

A model that only exposes its own streaming server can instead get a client
adapter, the way `dyafdb/agents/raon.py` wraps Raon's gateway.
