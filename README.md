<h1 align="center">Keep Moving, Robot</h1>

<div align="center">
  <a href="https://github.com/SuhZhang/AsyncRUA"><img src="https://img.shields.io/badge/Code-AsyncRUA-000000?logo=github&amp;logoColor=white" alt="Code · AsyncRUA" height="20"></a>
  <a href="https://arxiv.org/abs/2612.35234"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&amp;logoColor=white" alt="Paper · arXiv" height="20"></a>
  <a href="https://suhzhang.github.io/AsyncRUA/"><img src="https://img.shields.io/badge/Project-Page-0A7EA4" alt="Project Page" height="20"></a>
</div>

<p align="center">
  <a href="https://suhzhang.github.io/">Shihua Zhang</a><sup>*</sup>,
  <a href="https://github.com/Yuanshi9815">Zhenxiong Tan</a><sup>*</sup>,
  <a href="https://littlepure2333.github.io/home/">Shizun Wang</a>,
  <a href="https://florinshen.github.io/">Qiuhong Shen</a>,
  <a href="https://sites.google.com/site/sitexinchaowang/">Xinchao Wang</a><sup>†</sup><br>
  <a href="https://sites.google.com/view/xml-nus">xML Lab</a>, National University of Singapore<br>
  <sub><sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author</sub>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#main-results">Results</a> ·
  <a href="#spar-checkpoints">Checkpoints</a> ·
  <a href="#test-data">Test data</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#change-the-base-model">Other models</a>
</p>

**AsyncRUA** forecasts the next command as the arm executes the current one. The arm can start following the forecast while the robot-use agent (RUA) checks it against the latest images and robot state.

Both runs below start from the same state and use the same frozen model. The left panel dims whenever the **synchronous baseline** waits for the next command.

<p align="center">
  <a href="assets/basket.mp4">
    <img src="assets/basket.webp" width="100%" alt="Put the cream cheese in the basket. The baseline (left) finishes at 9.70 s and AsyncRUA (right) at 5.95 s. The timelines show model inference and robot execution for each run.">
  </a>
  <br>
  <sub>LIBERO-Object · <a href="https://suhzhang.github.io/AsyncRUA/?task=basket">Interactive demo</a> · <a href="assets/basket.mp4">Full replay (60 fps)</a></sub>
</p>

## Main results

We compared AsyncRUA with the synchronous baseline on **20,030 paired trials**. Both started from the same initial state in each trial. We used SPAR-9B-RL-LIBERO-Fast with BF16 weights, greedy decoding and one NVIDIA H100 per engine.

<p align="center">
  <img src="assets/main-results.svg" width="100%" alt="Table 1. AsyncRUA reduces mean episode time by factors of 1.45 on LIBERO, 1.36 on LIBERO-Plus and 1.28 on LIBERO-PRO.">
</p>

Speedup is the ratio of mean episode times (Baseline / AsyncRUA) before rounding. We include failed episodes and count the wait for the first command.

<details>
<summary>Table 1. Success rate and mean episode time</summary>

| Benchmark | Pairs | Baseline success | AsyncRUA success | Baseline time | AsyncRUA time | Speedup |
|:--|--:|--:|--:|--:|--:|--:|
| LIBERO | 2,000 | 99.45% | 99.30% | 11.47 s | **7.92 s** | **1.45×** |
| LIBERO-Plus | 10,030 | 90.15% | 90.50% | 12.91 s | **9.51 s** | **1.36×** |
| LIBERO-PRO | 8,000 | 77.85% | 79.40% | 14.86 s | **11.59 s** | **1.28×** |

</details>

## Quick start

The default setup requires Linux x86-64, an NVIDIA driver that supports CUDA 13, [uv](https://docs.astral.sh/uv/), [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html), Bash, curl and tar.

From the repository root, run AsyncRUA on the LIBERO-Object basket task shown above.

```bash
export WORK_DIR="$HOME/asyncrua-data"
bash setup.sh model libero
source "$WORK_DIR/envs/asyncrua/bin/activate"
python demo.py
```

The demo prints the outcome, episode time and turn count. It saves the video to `outputs/demo/basket/AsyncRUA/basket.mp4`.

Use `--method both` to run the baseline and AsyncRUA in sequence on one GPU.

```bash
# Basket comparison shown above
python demo.py --case basket --method both

# All four demos
python demo.py --case all --method both
```

| Case | Instruction | Suite | Task | Trial |
|:--|:--|:--|--:|--:|
| `basket` | Put the cream cheese in the basket | Object | 1 | 22 |
| `bowl` | Move the bowl from the cabinet to the plate | Spatial | 9 | 38 |
| `drawer` | Open the middle drawer of the cabinet | Goal | 0 | 32 |
| `stove` | Turn on the stove | Goal | 7 | 6 |

Task and trial IDs are zero-based. The demo records the external camera at 20 fps. The [project page](https://suhzhang.github.io/AsyncRUA/) shows the original H100 runs at 60 fps. Trajectories can vary with inference latency.

## SPAR checkpoints

The [default checkpoint](asyncrua/defaults.json) for `demo.py` and `evaluate.py` is **SPAR-9B-RL-LIBERO-Fast**, as in the paper. `setup.sh` downloads the weights to `$WORK_DIR/models/` and the [SPAR code](https://github.com/manyuan97/spar) to `third_party/SPAR/`.

| Checkpoint | Training stage | Inference |
|:--|:--|:--|
| [SPAR-9B-RL-LIBERO-Fast](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Fast) | LIBERO RL | Decodes actions directly. |
| [SPAR-9B-CoSFT](https://huggingface.co/manyuan97/SPAR-9B-CoSFT) | Supervised fine-tuning | Supports Fast and Think. The example below uses Fast. |
| [SPAR-9B-RL-LIBERO-Think](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Think) | LIBERO RL | Requires a [custom adapter](#change-the-base-model) to handle the reasoning prefix and timestamp each action field. |

> [!NOTE]
> AsyncRUA needs a fast base model. Long reasoning traces delay both the forecast and the first action fields used for correction. If the vision-language model is still reasoning when the arm finishes moving, the wait can erase the speedup.

<details>
<summary>Run SPAR-9B-CoSFT in Fast mode</summary>

```bash
model="$WORK_DIR/models/SPAR-9B-CoSFT"
uv tool run --from huggingface_hub==2.4.0 hf download manyuan97/SPAR-9B-CoSFT \
    --revision 3e02a671e422dd51a1d6ec1977de510913034004 --local-dir "$model"
python demo.py --case drawer --method both --model "$model" --output outputs/cosft
python evaluate.py --benchmark libero --method AsyncRUA --model "$model" --output outputs/cosft
```

</details>

The [SPAR model list](https://github.com/manyuan97/spar#models--datasets) also includes the SPAR-9B-CPT backbone and the dual-arm SPAR-9B-RL-RoboDojo policy.

## Test data

`setup.sh` downloads the BDDL task files, simulator assets and initial states, then checks the installation on CPU. Evaluation does not require demonstration trajectories.

| Benchmark | Source | Install | Trials per schedule |
|:--|:--|:--|--:|
| LIBERO | [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) | `bash setup.sh libero` | 40 tasks × 50 states = 2,000 |
| LIBERO-Plus | [Task definitions and states](https://github.com/sylvestf/LIBERO-plus) and [assets.zip](https://huggingface.co/datasets/Sylvest/LIBERO-plus) | `bash setup.sh libero_plus` | 10,030 variants × 1 state |
| LIBERO-PRO | [Simulator](https://github.com/Zxy-MLlab/LIBERO-PRO) and [perturbed tasks and states](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro) | `bash setup.sh libero_pro` | 40 tasks × 4 sets × 50 states = 8,000 |

After the quick start, install the two remaining benchmarks.

```bash
bash setup.sh libero_plus libero_pro
```

For an existing installation, `--check-data` verifies task counts and file paths and renders both camera views for the first trial. It runs on CPU.

```bash
for benchmark in libero libero_plus libero_pro; do
    python evaluate.py --benchmark "$benchmark" --check-data
done
```

For LIBERO-Plus, [the evaluator](asyncrua/libero.py) runs 2,402 Spatial, 2,518 Object, 2,591 Goal and 2,519 Long variants. LIBERO-PRO applies the `lan`, `object`, `swap` and `task` perturbations to each suite.

<details>
<summary>Existing environments and shared storage</summary>

Set `WORK_DIR` in each shell or pass `--work-dir`. All three simulators import a package named `libero`, so [setup.sh](setup.sh) creates a separate environment for each one.

```text
$WORK_DIR/
├── models/SPAR-9B-RL-LIBERO-Fast/
├── src/
│   ├── LIBERO/
│   ├── LIBERO-plus/
│   └── LIBERO-PRO/
└── envs/
    ├── asyncrua/
    ├── libero/
    ├── libero_plus/
    ├── libero_pro/
    ├── mesa/
    └── imagemagick/
```

- For **LIBERO-Plus**, extract the assets into `libero/libero/assets/`. The simulator uses ImageMagick from `$WORK_DIR/envs/imagemagick/`.
- For **LIBERO-PRO**, place the perturbed `libero_*` directories under `libero/libero/bddl_files/` and `libero/libero/init_files/`.

We use Python 3.12 and vLLM 0.34.0 for inference. The simulators use Python 3.10, MuJoCo 3.2.3, robosuite 1.4.0 and Mesa for CPU rendering.

If you already have the SPAR weights and inference environment, run `bash third_party/fetch_sources.sh` and `uv pip install -e .` in that environment. The [fetch script](third_party/fetch_sources.sh) pins the SPAR revision. The editable install registers the [Command Correction plugin](asyncrua/vllm_plugin.py) with vLLM.

</details>

## Evaluation

```bash
# AsyncRUA on LIBERO
python evaluate.py --benchmark libero --method AsyncRUA
```

```bash
# Synchronous baseline and AsyncRUA on all three benchmarks
for benchmark in libero libero_plus libero_pro; do
    for method in SyncRUA AsyncRUA; do
        python evaluate.py --benchmark "$benchmark" --method "$method"
    done
done
```

By default, `evaluate.py` writes metrics to `outputs/<benchmark>/<method>/shard-0-of-1/`.

- `episodes.jsonl` contains one row per trial. Match the two methods by `(suite, task_id, trial_id)`.
- `summary.json` reports the overall and per-suite results. `mean_episode_s` covers all trials. `mean_completion_s` covers successful trials only.

Use `--output` to keep separate runs. Only `demo.py` records video.

<details>
<summary>Split a benchmark across GPUs</summary>

Shard `K/N` runs trials `K, K+N, K+2N, ...` in the same order for both methods. This example splits LIBERO-PRO across two GPUs.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --benchmark libero_pro --method AsyncRUA --shard 0/2 &
CUDA_VISIBLE_DEVICES=1 python evaluate.py --benchmark libero_pro --method AsyncRUA --shard 1/2 &
wait
python evaluate.py --benchmark libero_pro --method AsyncRUA --merge 2
```

`--merge` checks trial IDs and model settings across shards and writes `summary.json` to the method directory.

</details>

### Evaluation protocol

Both [schedules](asyncrua/schedules.py) read the current end-effector pose and finger positions from MuJoCo.

- [Speculative Forecasting](asyncrua/speculative_forecasting.py) drafts the next command while the arm moves, using the latest images and the estimated state at the end of the motion. Only observed turns enter the model history.
- [Command Correction](asyncrua/command_correction.py) revises the command using the new observation. The model [reuses the forecast as a draft](asyncrua/draft_reuse.py) to speed up decoding. A completed field outside tolerance can trigger early braking. The gripper waits for the updated command.
- [Motion Blending](asyncrua/motion_blending.py) lets the [controller](asyncrua/controller.py) switch targets before the arm reaches the waypoint. This requires a ready forecast and two nearly aligned motions.

We cap each episode at 100 turns. At 20 Hz, the control budgets are 330 steps for Spatial, 420 for Object, 450 for Goal and 780 for Long, including idle steps.

The simulator uses measured inference times. The episode clock starts at the first observation and counts motion and waiting. It excludes rendering and communication. For requests longer than 2 s, the simulator pauses while the episode clock keeps running. If an update exceeds 2 s, the controller skips provisional motion and blending for that turn.

## Change the base model

If the new checkpoint uses the same prompt, image tokens, Fast decoding and relative action format, pass its path with `--model` as in the [CoSFT example](#spar-checkpoints).

### Write a model adapter

For another native RUA, implement [`NativeRUA`](asyncrua/native_rua.py) in `my_rua.py` at the repository root. The adapter handles model loading, prompts, action parsing and history. See the [Fast adapter](asyncrua/adapters/fast_action.py) for an example. All models share the [simulator](asyncrua/adapters/panda.py), controller and trial list.

Run `bash setup.sh libero` for the simulator. In your own inference environment, install NumPy and your model package. You can also put a local checkout in `third_party/MyRUA/`, which Git ignores.

Set `CHECKPOINT` to a path or model ID. The drawer demo compares both methods on the same GPU from the same initial state.

```bash
# Only needed for a local source checkout.
export PYTHONPATH="$PWD/third_party/MyRUA${PYTHONPATH:+:$PYTHONPATH}"

python demo.py --case drawer --method both --adapter my_rua:MyRUA --model "$CHECKPOINT" --output outputs/my_rua
python evaluate.py --benchmark libero --method AsyncRUA --adapter my_rua:MyRUA --model "$CHECKPOINT" --output outputs/my_rua
```

<details>
<summary>Set a different default model</summary>

Replace the `policy` entry in [defaults.json](asyncrua/defaults.json) and keep `simulator` unchanged.

```json
{
  "adapter": "my_rua:MyRUA",
  "source": "MyRUA",
  "checkpoint": "my-weights"
}
```

The loader adds `third_party/MyRUA/` to the Python path and looks for weights in `$WORK_DIR/models/my-weights/`. Omit `source` for an installed package.

For local weights, skip `bash setup.sh model`. This target installs vLLM and downloads a Hugging Face checkpoint using the configured `revision` and `weights_sha256`.

</details>

### Adapter interface

| Method | Behavior |
|:--|:--|
| `__init__(model, *, use_command_correction)` | Load the engine. Enable draft verification when `use_command_correction=True`. |
| `await warmup()` | Warm up the engine before timing starts. |
| `reset(instruction)` | Start a new episode with an empty history and the task instruction. |
| `await correct_command(state, frames, draft)` | Use the new observation to revise the draft or decode from scratch. Append the observation and valid response to the history. |
| `await forecast_command(target)` | Predict from the latest images and estimated state without changing the history. |
| `close()` | Release the engine after the last episode. |

`correct_command` and `forecast_command` return a [`Prediction`](asyncrua/native_rua.py) with token IDs, the command, the request duration in milliseconds and any completed fields in decoding order. An invalid forecast can still supply draft tokens with `command=None`.

The synchronous baseline always passes an empty draft to `correct_command`. AsyncRUA does so on the first turn. When a draft is available, record each completed field as `(name, value, elapsed_ms)`, measured from the time the engine queued the update. The controller uses these timestamps to brake.

`frames` holds two RGB views, `agentview` and `wrist`, each a 512 × 512 × 3 `uint8` array. State and command use the same keys. The state gives the absolute pose. The command gives offsets in centimeters and radians. A positive `width` opens the gripper, a negative value closes it and zero keeps it still.

```json
{"arm": {"x": 3.0, "y": 0.0, "z": -1.5, "roll": 0.0, "pitch": 0.0, "yaw": 0.02}, "gripper": {"width": 0.0}}
```

## Citation

If you find AsyncRUA useful for your research, please cite:

```bibtex
@article{zhang2026asyncrua,
  title   = {Keep Moving, Robot},
  author  = {Zhang, Shihua and Tan, Zhenxiong and Wang, Shizun and Shen, Qiuhong and Wang, Xinchao},
  journal = {arXiv preprint arXiv:2612.35234},
  year    = {2026}
}
```

## Acknowledgments

We thank the authors of [SPAR](https://github.com/manyuan97/spar), [vLLM](https://github.com/vllm-project/vllm), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO).
