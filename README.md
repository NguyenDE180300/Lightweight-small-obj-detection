# Lightweight Small Object Detection: LEVIR-Ship YOLOv8-P2 and Adaptive-SRM Variants

This repository brings together research code for lightweight small-object
detection and a deployment prototype for running trained detectors through a
web app. The experiments use YOLOv8n-P2 as a compact baseline and explore
feature-enhancement modules for small or low-contrast targets, including
appearance cues, SRM/Adaptive-SRM guidance, attention, and feature-fusion
variants. The goal is to study the accuracy–complexity trade-off; this repo is
an experimental project, not a claim that every listed variant improves every
dataset.

## Research and experiment workflow

The training side focuses on defining and comparing YOLO model variants under
documented dataset splits, seeds, and training settings. The main workflow is:

1. Prepare the dataset in YOLO format and preserve the split manifest.
2. Select a baseline or feature-enhancement architecture from the experiment
   index and initialize compatible weights from `yolov8n.pt`.
3. Train each model/seed run and retain its configuration, logs, and
   checkpoints in the run output directory.
4. Evaluate validation and test splits, then aggregate per-seed metrics for
   comparisons. TinyPerson evaluation must follow its benchmark's image/window
   and merge protocol; its numbers should not be mixed with unmerged-window
   results.

The research code and model index are separate from the demo app: the app loads
the configured deployment checkpoints and is intended for interactive
inference, not for training or official dataset evaluation.

## Repository map

| Path | Purpose |
|---|---|
| `ultralytics/` | Project-local Ultralytics implementation with custom model components. |
| `model_cfg/` | Public index and notes for architecture variants; see its README for module details. |
| `prepare_yolo_data.py`, `run_experiment.py` | Dataset preparation and training-run orchestration. |
| `collect_results.py` | Collect per-run results and aggregate metrics across seeds. |
| `inference_bundle/` | Workstation UI, router, inference gateway, and Jetson API deployment files. |
| `results/`, `runs/` | Result/run locations; large datasets and deployment weights are not distributed here. |

The public `model_cfg/` directory is an index of experiment variants. Full YAML
model definitions, trained checkpoints, datasets, and API credentials are kept
outside this repository unless explicitly listed as public artifacts.

## Inference Studio app

Inference Studio is a browser-based interface for interactive detection on
LEVIR-Ship, Varroa, and TinyPerson. It displays the uploaded image beside the
detection result, offers model precision and inference settings, and reports
model/runtime and resource metrics. A local ONNX dataset router can suggest
which dataset model to use; the dataset selector remains available as a manual
override. The configured detector is chosen for the selected dataset.

The app is split into two parts in the Jetson deployment: the workstation
serves the HTML/CSS/JavaScript frontend and FastAPI gateway, while the Jetson
runs the detector API and GPU inference. The same UI can also be run in local
inference mode when its checkpoints and runtime are available on the host.

### App request flow

```text
Browser: upload image and settings
        ↓
Workstation UI + FastAPI gateway
        ├── ONNX router (CPU): suggests a dataset
        ├── User may override the dataset; gateway selects its configured model
        └── Large image handling: split into overlapping tiles when applicable
                    ↓ USB network
Jetson FastAPI API: validates request and resolves checkpoint from manifest
                    ↓
Jetson GPU: preprocess → model inference → postprocess/NMS
                    ↓
Response: detections + annotated image + timing/resource metrics
                    ↓
Browser renders the result and detailed metrics
```

The router only makes a dataset suggestion; it does not select arbitrary
checkpoint files. The Jetson API accepts checkpoint IDs from its manifest, so
weights are not uploaded from the browser with each request. Images larger than
the configured limit are tiled and detections are merged; TinyPerson uses its
configured tiled-inference behavior. The Jetson API currently documents FP32
and FP16 support. See the deployment guides for the active backend's exact
precision options and setup:

- [Workstation UI and router](inference_bundle/WORKSTATION_UI.md)
- [Jetson Orin inference API](inference_bundle/jetson_api/README.md)

<p align="center">
  <img src="docs/images/Inference_studio_1.png" alt="Inference Studio: image upload, detection result, and runtime/resource summary" width="49%">
  <img src="docs/images/inference_studio_2.png" alt="Inference Studio: detailed preprocessing, model, and pipeline metrics" width="49%">
</p>

The experimental baseline is YOLOv8n-P2, defined by
`yolov8n_p2_levir_baseline.yaml`, with the standard `Detect` head and pretrained
weight transfer through `model.load(..., smart_transfer=True)`. It contains
3,352,396 parameters, with 358 tensors transferred. The ASRM experiments add
modules or routing layers to this shared baseline.

> **Naming policy:** Public YAML and experiment names use the `baseline_` prefix
> or describe the module/technical objective. They do not use personal names or
> names of unrelated repositories.

The YOLO training code is independent of, and runs alongside,
`Levir_ship_training/` (the mmdetection project). It uses the bundled local
Ultralytics implementation in `ultralytics/`, based on `YOLO_custom_org`,
vanilla v8.4.67, and the ASRM modules documented in `model_cfg/README.md`. Avoid
running `pip install ultralytics` in the target environment, as that could
overwrite the project-local implementation.

> **Augmentation policy (effective 2026-09-08):** New runs launched through
> `run_experiment.py` use `mosaic=0.0`. Historical runs retain the augmentation
> settings used during their original training and should not be directly pooled
> with the no-mosaic group for a controlled augmentation ablation. The explicit
> name `baseline_gap_factorized_k15_nomosaic` is retained to identify the first
> no-mosaic baseline.

The documented experiment matrix uses 10 cases × 3 seeds (42/43/44), with the
same data, epochs, batch size, image size, pretrained initialization, and model
scale (`n`) for a fair comparison. Core architecture cases include:

| Case | Architecture |
|---|---|
| `baseline_p2` | Unmodified YOLOv8-P2 (`ultralytics/cfg/models/v8/yolov8-p2.yaml`). |
| `p2_asrm_fusion` | Version 1: gated SRM residuals are added to **both P2 and P3** through two independent taps. |
| `input_asrm_auxiliary` | Version 2: SRM is computed from the original image and used as auxiliary attention at P2; the detection path is unchanged. |
| `input_asrm_guided_p2` | Version 3: SRM from the original image guides **both P2 and P3** during training and evaluation. |
| `asrm_candidate_sparse_refine_p2p3` | K4/K5/K8 candidates → P2/P3 detail and P4/P5 background prototypes → verifier → sparse refinement of P2/P3. |

For architecture details, constructor parameters, and how image/feature-level
modules access the original image without a Model wrapper, see
`model_cfg/README.md`.

## Joint Varroa experiment notebook

`../ASRM_matrix_both_datasets.ipynb` (in the parent project directory)
orchestrates this project and `../Varroa_asrm_training/` in one run. It retrieves
each dataset's code and data from its corresponding Hugging Face repository,
prepares each dataset with its own script, and trains four cases across seeds
sequentially while preserving the separately verified hyperparameters and
splits. Then `../combine_results.py` combines the two aggregate CSV files into a
single DataFrame with a `dataset` column. It places dataset results side by side;
it does not combine mAP values across datasets.

## Shared baseline training setup

`run_experiment.py` uses `pretrained=yolov8n.pt`, `imgsz=512`, `batch=8`,
`epochs=100`, `patience=20`, and seeds 42/43/44. Cases share transfer-learning
setup, input size, batch size, seeds, and a **fixed data split**. The intended
differences are the architecture and/or loss of each experiment.

`prepare_yolo_data.py` sorts 3,896 crop stems, shuffles them with
`random.Random(42).shuffle(stems)`, and assigns them sequentially to train/val/test
with counts of **2320/788/788**. The split generated with seed 42 is fixed and
shared by training seeds 42/43/44. Because this is a random crop-level split,
crops from the same source scene may still appear in more than one split.

### Pretrained weight transfer by case

| Case | Transfer from `yolov8n.pt` |
|---|---|
| `baseline_p2` | Direct key-and-shape matching; backbone indices remain `0..9`. |
| `p2_asrm_fusion` | Direct transfer; ASRM modules are placed after the backbone, so indices do not shift. |
| `input_asrm_auxiliary` | Remap backbone keys from `model.i.*` to `model.(i+1).*` because of `Identity@0`. |
| `input_asrm_guided_p2` | Remap backbone keys from `model.i.*` to `model.(i+1).*` because of `Identity@0`. |
| `asrm_candidate_sparse_refine_p2p3` | Remap backbone keys from `model.i.*` to `model.(i+1).*` because of `Identity@0`. |

Remapping loads only tensors whose destination key and shape match, and raises
an error if no tensors can be transferred. P2/head/ASRM layers without matching
layers in `yolov8n.pt` use their own initialization. Set `--pretrained ''` to
train from scratch.

Benchmark conclusions should use the mean ± standard deviation across the three
seeds in `comparison_yolo_aggregate.csv`. `delta_bbox_mAP_mean` always uses
`baseline_p2` on the same fixed split as its reference.

## Training workflow (`Levir_ship_training_YOLO.ipynb`)

1. Download `code/Levir_ship_training_YOLO_code.zip` (the project source) and
   the existing **`data/levir_ship_data.zip` from Hugging Face**. Reuse the same
   mmdetection data archive; do not download or duplicate the image files.
2. `pip install -r requirements.txt`.
3. `prepare_yolo_data.py` builds `images/{train,val,test}` and
   `labels/{train,val,test}` layouts plus `data.yaml` using **symlinks** to
   `LevirShipData/All Images` and `All Annotations`; it does not copy the 863 MB
   of images. It uses the fixed random crop split generated with seed 42 and
   writes all stems to `split_manifest.json` for verification.
4. Run `run_experiment.py --case <case> --seed <seed> --data-yaml data.yaml
   --pretrained yolov8n.pt ...` to transfer weights, train, and test one
   (case, seed) run via `ultralytics.YOLO(...).train()` and
   `.val(split="test")`. The run writes `test_metrics.json` to
   `work_root/<case>/seed_<seed>/`.
5. Run `collect_results.py --seeds 42 43 44` to collect the configured runs into
   a raw CSV and an aggregate mean ± standard deviation CSV (`*_aggregate.csv`),
   including `delta_bbox_mAP_mean` relative to `baseline_p2`.

## Verification status before publication to Hugging Face

- `prepare_yolo_data.py` was run on the local data mirror and produced the
  expected 2320/788/788 split with no duplicate stems across splits.
- All four configurations were exercised through
  `ultralytics.YOLO(...).train()` and `.val(split="test")` on CPU for one epoch
  using a small subset of real images. The dataloader read labels, and loss,
  backpropagation, checkpointing, and validation completed for the baseline and
  all three ASRM variants.
- Pretrained transfer (`load_pretrained` in `run_experiment.py`) was tested by
  directly comparing loaded tensor values with the original `yolov8n.pt`
  checkpoint. Transfer was verified for all four cases, including the two that
  require index remapping (`input_asrm_auxiliary` and `input_asrm_guided_p2`; see
  `model_cfg/README.md`).
- `collect_results.py` was tested on synthetic data for four cases × three
  seeds and produced the expected raw and aggregate CSVs.
- **Full-scale GPU training has not been completed.** These checks validate the
  pipeline; they are not full-scale benchmark results.
- Input ASRM Auxiliary (Version 2) currently only exposes `last_attention_map`
  on the module; it does not yet implement an auxiliary loss. Therefore, in this
  experiment matrix it trains identically to the baseline and does not change
  P2. To test its potential effect, add a loss that uses the attention map.

## RGB + Saturation + Quality variant

`baseline_gap_factorized_k15_rgb_saturation_quality` keeps the RGB + Saturation
input (four-channel first convolution), FPN-only P5→P2, GAP ChannelAttention,
P2-only Detect head, and Factorized TAL K15. Its only change is enabling the
existing IoU quality head with `quality_head=true` and
`quality_score_mode=cls_mul_q`; the inference score is
`sigmoid(class_logit) * sigmoid(quality_logit)`. The quality target is the IoU
between predicted and ground-truth boxes for positive assignments and zero for
background. It uses the default BCE loss with `quality_gain=0.5`; hard-negative
mining is disabled. The input path, backbone, neck, augmentation, and pretrained
weight remapping remain unchanged.

## Saturation-guidance variants

- `baseline_gap_factorized_k15_rgb_saturation_stem`: the backbone receives
  three-channel RGB; saturation passes through a separate small CNN stem and is
  added to backbone P2 as a residual with `gamma=0`.
- `baseline_gap_factorized_k15_rgb_saturation_guided_p3_residual`: saturation
  generates only the spatial gate; the residual content comes from semantic F3
  and is added to the final F2 with `gamma=0`.
- `baseline_gap_factorized_k15_rgb_saturation_feature_filter`: a softmax
  selector blends F3/F4 at each spatial position, then a sigmoid mask filters
  the context before it is added to F2 as a residual.

All three preserve P5/SPPF, FPN-only P5→P2, GAP, P2-only Detect at stride 4,
and FTAL K15. They do not add PAN, ASRM, a quality head, or another detection
scale. The stems and filters are used during both training and inference, and
their learned gains are initialized to zero so the modules begin near identity.

### P2→P3 guidance ablations

- `baseline_gap_factorized_k15_rgb_saturation_filtered_guided_p3_residual`: the
  original P2 still flows directly into the final P2 fusion. A filtered P2 is
  used only in the guidance branch, where it is downsampled and gated before
  being added to P3 as a residual with `alpha3=0`.
- `baseline_gap_factorized_k15_rgb_saturation_dual_gate_p3_residual`: does not
  create a filtered P2 replacement. Mask `Mf` selects reliable P2 features and
  mask `Mg` checks P2/P3 compatibility; `Mf_down * Mg * P2_down` is added to P3
  as a residual with `alpha3=0`.

### Post-FPN F2 saturation ablations

These three variants do not modify the P2 backbone. They take `F2_base` after
the standard FPN path P5→P4→P3→P2 and add a residual before GAP/Detect:
`stem_f2` adds the saturation stem directly; `guided_p3_f2` uses F3 as content
with a gate generated from F2 and saturation; `regularized_f2_fusion` uses a
small `C_mid`, GN, a depthwise selector, and Dropout2d to limit overfitting. All
gains start at zero, so `F2_out == F2_base` exactly at initialization.
