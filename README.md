# AI Gen Image Stats

A modular framework for training and evaluating generative AI models (GANs, Diffusion Models) and classifiers for research purposes. This project enables rapid experimentation with synthetic data augmentation and model comparisons.

## Overview

This repository implements a **Vertical Slice + Base Class** architecture pattern that prioritizes:

- **Code Reusability**: Shared training logic through base classes
- **Testability**: Four-tier testing strategy (unit, component, integration, smoke)
- **Rapid Experimentation**: Self-contained experiment types with configuration-driven workflows
- **CPU-First Development**: All code testable on CPU without GPU requirements

## Features

- **Multiple Experiment Types**:
  - **Data Preparation**: Reproducible train/val splitting with JSON split files
  - **Diffusion Models**: DDPM for synthetic image generation
  - **Sample Selection**: Quality-based filtering of generated samples using k-NN distance in feature space
  - **Classifiers**: InceptionV3, ResNet (50/101/152) for classification tasks with per-class evaluation metrics
  - **GANs**: (Planned) Adversarial training for image generation

- **Comprehensive Testing**: Four-tier strategy from fast unit tests to GPU smoke tests

- **Configuration Management**: YAML-based configs with CLI overrides

- **Class Balancing**: WeightedRandomSampler, downsampling, upsampling, and class-weighted loss for imbalanced datasets

- **Metrics & Evaluation**: FID, IS, PR-AUC, ROC-AUC for model evaluation

## Architecture

```
src/
├── base/              # Base classes for trainers, models, data loaders
├── experiments/       # Self-contained experiment implementations
│   ├── data_preparation/  # Dataset splitting and preparation
│   │   ├── config.py       # Config validation
│   │   └── prepare.py      # Scanning and splitting logic
│   ├── classifier/    # Classification models and training
│   │   ├── config.py       # Config validation
│   │   ├── trainer.py      # Training and evaluation logic
│   │   └── evaluation_report.py  # Cross-experiment evaluation reports
│   ├── diffusion/     # Diffusion models (DDPM)
│   │   ├── config.py       # Config validation
│   │   ├── train.py        # Training logic
│   │   └── generate.py     # Generation logic
│   ├── sample_selection/  # Quality-based sample filtering
│   │   ├── config.py       # Config validation
│   │   ├── selector.py     # Scoring and selection pipeline
│   │   ├── report.py       # CSV/JSON report generation
│   │   └── evaluation_report.py  # Cross-experiment selection-eval reports
│   └── gan/          # GAN models (planned)
├── utils/            # CLI, config, device management, metrics
└── data/             # Dataset implementations and transforms

tests/                # Mirror of src/ structure with test tiers
configs/              # User experiment configurations (YAML)
outputs/              # Training outputs (gitignored)
```

**Note:** Example configuration files are provided in the `configs/examples/` directory. The system uses **strict mode** — all parameters must be explicitly specified in your config file; there are no implicit defaults.

## Installation

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (optional, but recommended for training)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd ai-gen-image-stats

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies (for testing)
pip install -r requirements-dev.txt

# Install npm dependencies (sets up git pre-commit hooks via husky)
npm install

# Build the docker image
docker build -t kktsuji/pytorch-2.9.0-cuda12.8-cudnn9 .
```

### Slack Notifications (Optional)

To receive Slack notifications when experiments complete or fail:

1. Create a Slack incoming webhook: https://api.slack.com/messaging/webhooks
2. Copy `.env.example` to `.env` and set `SLACK_WEBHOOK_URL`
3. Notifications are sent automatically — no config changes needed

## Quick Start

### Building the In-House Images from the Raw Tiles

The in-house training images are 40×40 ROIs cut from 16-bit microscope tiles at
cell coordinates from a CAD tool. The raw data is not in the repository: link it
under `data/` (gitignored) first.

```bash
ln -s <raw tile directory> data/in-house-raw                    # <sample>/*after*/*_sNNN_chNN.tif
ln -s <coordinate directory> data/in-house-cell-coordinates     # <sample>/<pool>.csv (img_no,x,y)
pip install -r requirements-data.txt                            # OpenCV, for the rendering

cp configs/examples/roi-extraction.yaml configs/roi-extraction.yaml
python -m src.main configs/roi-extraction.yaml --mode catalog   # cell catalog (cells.json)
python -m src.main configs/roi-extraction.yaml --mode extract   # lossless 16-bit ROIs
python -m src.main configs/roi-extraction.yaml --mode render    # training images
```

The catalog records which cells are used and under which class (taken from an
existing class layout); the extraction keeps the 16-bit values; the rendering
method (`pseudo_rgb8_vstretch`, the transform of the current `data/in-house`
images) is chosen by name, so other transforms reuse the first two steps.

### Preparing a Dataset Split

```bash
# Prepare reproducible train/val split
python -m src.main configs/data_preparation.yaml
```

This scans the class directories, shuffles with a fixed seed, and writes a JSON split file used by all downstream experiments.

### Training a Classifier

```bash
# Train with config file
python -m src.main configs/classifier/baseline.yaml

# Train with InceptionV3
python -m src.main configs/classifier/inceptionv3.yaml
```

### Evaluating a Classifier

```bash
# Evaluate a trained classifier on validation set
python -m src.main configs/classifier.yaml --mode evaluate \
  --evaluation.checkpoint outputs/classifier/checkpoints/best_model.pth
```

This runs inference on the split named by `evaluation.split` (default `val`) and writes per-class metrics (precision, recall, F1, AUC) and a confusion matrix. The held-out `test` split is written to the canonical `reports/evaluation.json` (what the evaluation report aggregates); other splits are written split-tagged as `reports/evaluation_<split>.json` (e.g. `evaluation_val.json`) so a `val` pass cannot clobber the `test` report.

### Training a Diffusion Model

```bash
# Train diffusion model
python -m src.main configs/diffusion.yaml
```

### Selecting High-Quality Generated Samples

After generating synthetic images, filter out low-quality samples by comparing them to real training data in feature space:

```bash
# Select best generated samples (one class per run)
python -m src.main configs/examples/sample-selection.yaml
```

This extracts features from both real and generated images using a pretrained backbone (InceptionV3/ResNet), scores each generated sample by its k-NN distance to the real data manifold, and outputs:

- **Selected samples** copied to the output directory
- **Quality report** (CSV) with per-sample scores and selection status
- **Accepted samples JSON** compatible with `SplitFileDataset` for downstream training
- **Summary** (JSON) with dataset-level metrics (FID, precision, recall)

Selection modes (configured in YAML): `top_k` (best N), `percentile` (top X%), or `threshold` (below distance cutoff). See [configs/examples/sample-selection.yaml](configs/examples/sample-selection.yaml) for a complete example.

### Inference and Sample Generation

The diffusion module provides two ways to generate samples from trained models:

#### Using Config-Based Generation

```bash
# Generate samples using config file (recommended for CLI)
python -m src.main configs/diffusion-generate.yaml
```

#### Using Docker

```bash
# For training diffusion model
docker run --rm -it --gpus all --network=host --shm-size=4g \
  -v $PWD:/work -w /work --user $(id -u):$(id -g) \
  kktsuji/nvidia-cuda12.8.1-cudnn-runtime-ubuntu24.04 \
  python3 -m src.main configs/diffusion.yaml

# For classifier training
docker run --rm -it --gpus all --network=host --shm-size=4g \
  -v $PWD:/work -w /work --user $(id -u):$(id -g) \
  kktsuji/nvidia-cuda12.8.1-cudnn-runtime-ubuntu24.04 \
  python3 -m src.main configs/classifier.yaml

# For smoke testing on GPU
docker run --rm -it --gpus all --network=host --shm-size=4g \
  -v $PWD:/work -w /work --user $(id -u):$(id -g) \
  kktsuji/nvidia-cuda12.8.1-cudnn-runtime-ubuntu24.04 \
  pytest -m smoke
```

#### Using Python API (Inference-Only)

For inference-only workflows without training dependencies, use sampler functions directly:

```python
import torch
from src.experiments.diffusion.model import create_ddpm, EMA
from src.experiments.diffusion.sampler import sample, sample_by_class

# Load trained model from checkpoint
model = create_ddpm(image_size=64, num_classes=2, device="cuda")
checkpoint = torch.load("outputs/checkpoints/best_model.pth")
model.load_state_dict(checkpoint["model_state_dict"])

# (Optional) Load EMA weights for better quality
ema = EMA(model, decay=0.9999, device="cuda")
if "ema_state_dict" in checkpoint:
    ema.load_state_dict(checkpoint["ema_state_dict"])

# Generate unconditional samples (no optimizer/dataloader needed!)
samples = sample(model, "cuda", num_samples=64, use_ema=True, ema=ema)

# Generate conditional samples with guidance
labels = torch.tensor([0, 1] * 32, device="cuda")  # Alternating classes
samples = sample(
    model, "cuda",
    num_samples=64,
    class_labels=labels,
    guidance_scale=3.0,
    use_ema=True,
    ema=ema,
)

# Generate balanced samples across all classes
samples, labels = sample_by_class(
    model, "cuda",
    samples_per_class=10,
    num_classes=2,
    guidance_scale=3.0,
    use_ema=True,
    ema=ema,
)
```

**Note:** All parameters must be specified in the configuration file. Individual values can be overridden via CLI (e.g., `--mode generate` or `--model.architecture.image_size 60`). See [Configuration](#configuration) for details.

## Configuration

### Configuration Structure

The configuration is organized into logical sections:

- **`compute`**: Device and seed settings
- **`model`**: Model architecture, diffusion parameters, and conditioning
  - `architecture`: U-Net architecture parameters
  - `diffusion`: Diffusion process parameters
  - `conditioning`: Conditional generation settings
- **`data`**: Dataset paths, loading, and augmentation
  - `paths`: Train and validation data paths
  - `loading`: Batch size, workers, memory settings
  - `augmentation`: Data augmentation settings
- **`output`**: Output directory structure
  - `base_dir`: Base output directory
  - `subdirs`: Subdirectories for logs, checkpoints, samples, generated images
- **`training`**: Training-specific parameters
  - `optimizer`: Optimizer configuration
  - `scheduler`: Learning rate scheduler
  - `ema`: Exponential moving average
  - `checkpointing`: Checkpoint saving
  - `validation`: Validation settings
  - `visualization`: Training visualization
  - `performance`: Performance optimizations
  - `resume`: Resume training settings
- **`generation`**: Generation-specific parameters
  - `sampling`: Sampling parameters
  - `output`: Generation output settings

See [configs/examples/diffusion.yaml](configs/examples/diffusion.yaml) for a complete example.

### Strict Mode

The configuration system operates in **strict mode**: all parameters must be explicitly specified in your config file. There are no implicit defaults — the system validates config structure but does not fill in missing values. If a required parameter is missing, validation will raise an error.

### Diffusion Model Configuration

#### Common Parameters

These parameters apply to both training and generation modes:

```yaml
experiment: diffusion
mode: train # Options: train, generate

# Compute configuration
compute:
  device: cuda # Options: cuda, cpu, auto
  seed: 42 # Random seed for reproducibility (null for random)

# Model configuration
model:
  architecture:
    image_size: 40
    in_channels: 3
    model_channels: 64
    channel_multipliers: [1, 2, 4]
    use_attention: [false, false, true]

  diffusion:
    num_timesteps: 1000
    beta_schedule: cosine
    beta_start: 0.0001
    beta_end: 0.02

  conditioning:
    type: null # Options: null (unconditional), "class" (class-conditional)
    num_classes: null # Required if type="class"
    class_dropout_prob: 0.1

# Data configuration (image_size derived from model)
data:
  paths:
    train: data/train
    val: null

  loading:
    batch_size: 32
    num_workers: 4
    pin_memory: true
    shuffle_train: true
    drop_last: false

  # Class balancing for imbalanced datasets (all disabled by default)
  balancing:
    weighted_sampler:
      enabled: false
      method: inverse_frequency # Options: inverse_frequency, effective_num, manual
      beta: 0.999 # For effective_num method
      replacement: true
      num_samples: null # null = dataset length
    downsampling:
      enabled: false
      target_ratio: 1.0 # 1.0 = perfectly balanced
    upsampling:
      enabled: false
      target_ratio: 1.0
    class_weights:
      enabled: false
      method: inverse_frequency
      normalize: true

  augmentation:
    horizontal_flip: true
    rotation_degrees: 0
    color_jitter:
      enabled: false
      strength: 0.1

# Output configuration
output:
  base_dir: outputs
  subdirs:
    logs: logs
    checkpoints: checkpoints
    samples: samples
    generated: generated
```

#### Training Mode Configuration

Training mode includes comprehensive training parameters:

```yaml
mode: train

training:
  epochs: 200

  # Optimizer configuration
  optimizer:
    type: adam
    learning_rate: 0.0001
    weight_decay: 0.0
    betas: [0.9, 0.999]
    gradient_clip_norm: null

  # Scheduler configuration
  scheduler:
    type: null # Options: null, cosine, step, plateau
    T_max: auto # Auto sets to number of epochs
    eta_min: 1.0e-6

  # EMA configuration
  ema:
    enabled: true
    decay: 0.9999

  # Checkpointing configuration
  checkpointing:
    save_frequency: 10
    save_best_only: false
    save_optimizer: true

  # Validation configuration
  validation:
    enabled: true
    frequency: 1
    metric: loss

  # Visualization configuration (training-time sampling)
  visualization:
    enabled: true
    interval: 10
    num_samples: 8
    guidance_scale: 3.0

  # Performance optimizations
  performance:
    use_amp: false # Automatic mixed precision
    use_tf32: true # TF32 on Ampere+ GPUs
    cudnn_benchmark: true
    compile_model: false # PyTorch 2.0+ torch.compile

  # Resume training configuration
  resume:
    enabled: false
    checkpoint: null
    reset_optimizer: false
    reset_scheduler: false
```

#### Generation Mode Configuration

Generation mode is used to generate images from a trained checkpoint:

```yaml
mode: generate

generation:
  checkpoint: path/to/model.pth # Required for generate mode

  # Sampling configuration
  sampling:
    num_samples: 100
    guidance_scale: 3.0
    use_ema: true

  # Output configuration
  output:
    save_individual: true
    save_grid: true
    grid_nrow: 10
```

#### Complete Example

See [configs/examples/diffusion.yaml](configs/examples/diffusion.yaml) for a complete, documented example configuration.

## Logging

The project uses Python's `logging` library for application-level logging, providing both console output and persistent log files with configurable verbosity levels.

### Application Logging vs Metrics Logging

The project maintains two complementary logging systems:

- **Application Logging** (Python `logging` library): Runtime events, debugging information, system messages, errors
  - Handles: INFO, DEBUG, WARNING, ERROR, CRITICAL messages
  - Output: Console + log files
  - Examples: "Training started", "Checkpoint saved", "Device detected: cuda"

- **Metrics Logging** (Experiment-specific loggers): Training metrics, generated images, evaluation results
  - Handles: Scalar metrics, confusion matrices, sample images
  - Output: CSV files, PNG images, YAML hyperparams
  - Examples: Loss curves, accuracy metrics, generated samples

### Log Levels

Logging verbosity can be controlled through five standard levels:

- **DEBUG** (10): Detailed diagnostic information (batch shapes, memory usage, internal state)
- **INFO** (20): Important progress and status messages (default)
- **WARNING** (30): Warnings about potential issues (low learning rate, missing optional parameters)
- **ERROR** (40): Errors that affect results but don't crash the application
- **CRITICAL** (50): Unrecoverable errors that require stopping execution

### Configuration

Configure logging in your experiment YAML file:

```yaml
logging:
  # Console logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL
  console_level: INFO

  # File logging level (can be more verbose than console)
  file_level: DEBUG

  # Log format string
  format: "%(asctime)s | %(name)s | %(levelname)s | %(message)s"

  # Date format for timestamps
  date_format: "%Y-%m-%d %H:%M:%S"

  # Module-specific log levels (optional)
  module_levels:
    src.experiments.classifier.trainer: DEBUG
    src.base.trainer: INFO
    src.utils.device: WARNING
```

**Configuration Notes:**

- `console_level` and `file_level` can differ, allowing verbose file logs while keeping console clean
- If the `logging` section is omitted, defaults to INFO for console and DEBUG for file
- Module-specific levels provide fine-grained control over logging verbosity

### Log Files

Logs are automatically saved to timestamped files in your experiment's output directory:

**Location Pattern:** `{output.base_dir}/{output.subdirs.logs}/log_YYYYMMDD_HHMMSS.log`

**Examples:**

- `outputs/classifier-test/logs/log_20260217_143022.log`
- `outputs/diffusion-test/logs/log_20260217_091530.log`

### Example Log Output

```
2026-02-17 14:30:22 | src.main | INFO | ================================================================================
2026-02-17 14:30:22 | src.main | INFO | CLASSIFIER EXPERIMENT STARTED
2026-02-17 14:30:22 | src.main | INFO | ================================================================================
2026-02-17 14:30:22 | src.main | INFO | Log file: outputs/classifier-test/logs/log_20260217_143022.log
2026-02-17 14:30:22 | src.main | INFO | Console log level: INFO
2026-02-17 14:30:22 | src.main | INFO | File log level: DEBUG
2026-02-17 14:30:22 | src.main | INFO | Using device: cuda
2026-02-17 14:30:22 | src.main | INFO | Random seed set to: 42
2026-02-17 14:30:23 | src.experiments.classifier.trainer | INFO | Starting training for 100 epochs
2026-02-17 14:30:24 | src.base.trainer | INFO | Epoch 1/100 started
2026-02-17 14:30:45 | src.base.trainer | INFO | Epoch 1 completed | Avg Loss: 0.6234, Accuracy: 65.23%, Time: 21.3s
2026-02-17 14:30:46 | src.base.trainer | INFO | Checkpoint saved: outputs/classifier-test/checkpoints/epoch_001.pt
```

### Enabling Verbose Logging

For troubleshooting, change the console log level to DEBUG:

```yaml
logging:
  console_level: DEBUG # Show detailed diagnostic information
```

This will display additional information such as:

- Batch shapes and data loading details
- Memory usage statistics
- Model architecture details
- Optimizer and scheduler state

## TensorBoard Integration

The project supports TensorBoard for real-time training visualization alongside traditional CSV logging.

### Quick Start

1. **Enable TensorBoard** in your config file:

```yaml
logging:
  metrics:
    tensorboard:
      enabled: true
```

2. **Run training** as usual:

```bash
python -m src.main configs/classifier.yaml
```

3. **Launch TensorBoard**:

```bash
tensorboard --logdir outputs/your-experiment/tensorboard
```

4. **View in browser**: Navigate to http://localhost:6006

### Features

- **Scalar Metrics**: Loss, accuracy, and learning rate curves updated every epoch
- **Image Visualization**: Sample predictions, confusion matrices, and generated images
- **Denoising Process**: Step-by-step denoising sequence visualization (diffusion only)
- **Histogram Analysis**: Weight and gradient distributions (optional, disabled by default)
- **Hyperparameter Tracking**: Full training configuration logged at run start

### Output Structure

TensorBoard logs are saved alongside existing CSV outputs:

```
outputs/experiment_name/
├── logs/          # Application logs
├── checkpoints/
│   ├── checkpoint_epoch_N.pth
│   ├── best_model.pth
│   ├── latest_checkpoint.pth
│   └── final_model.pth
├── metrics/       # CSV metrics
├── samples/       # Image samples
└── tensorboard/   # TensorBoard event files
    └── events.out.tfevents.*
```

### Configuration Options

```yaml
logging:
  metrics:
    csv:
      enabled: true # CSV logging is always enabled

    tensorboard:
      enabled: false # Set to true to enable TensorBoard
      log_dir: null # null = auto (outputs/<name>/tensorboard)
      flush_secs: 30 # Flush frequency in seconds
      log_images: true # Log images (confusion matrices, samples)
      log_histograms: false # Log weight/gradient histograms (expensive)
      log_graph: false # Log model computational graph (once at start)
```

See `configs/classifier.yaml` or `configs/diffusion.yaml` for full option reference.

### Comparing Multiple Runs

```bash
# Compare two experiments side by side
tensorboard --logdir_spec=run1:outputs/exp1/tensorboard,run2:outputs/exp2/tensorboard

# Custom port
tensorboard --logdir outputs/experiment/tensorboard --port 6007
```

### Metrics Naming

**Classifier**: `metrics/train_loss`, `metrics/train_accuracy`, `metrics/val_loss`, `metrics/val_accuracy`, `metrics/learning_rate`, `images/predictions`, `confusion_matrix/matrix`

**Diffusion**: `metrics/train_loss`, `metrics/val_loss`, `metrics/ema_decay`, `images/samples`, `denoising/process`, `denoising/figure`

## Linting

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting, and [Pyright](https://github.com/microsoft/pyright) for static type checking.

### Running Linters

```bash
# Run all linters (same checks as the pre-commit hook)
npm run lint

# Or run each tool individually
ruff check .           # lint
ruff format --check .  # format check
pyright                # type check
```

### Pre-commit Hooks

Git pre-commit hooks are managed with [Husky](https://typicode.github.io/husky/). After running `npm install`, the hooks are installed automatically and the three checks above run on every `git commit`.

To trigger the hooks manually without committing:

```bash
npm run lint
# or directly
bash .husky/pre-commit
```

## Testing

This project uses a comprehensive **four-tier testing strategy** that balances speed, coverage, and practical validation needs. All code is testable on CPU without GPU requirements.

### Test Tiers

Our testing hierarchy from fastest to slowest:

#### Tier 1: Unit Tests (< 100ms per test)

- **Purpose**: Immediate feedback during development
- **Scope**: Pure logic, configuration parsing, utility functions, model instantiation
- **Requirements**: CPU only, no heavy dependencies
- **When to Run**: On every file save, every commit

#### Tier 2: Component Tests (1-5 seconds per test)

- **Purpose**: Validate component behavior with minimal computation
- **Scope**: Model forward passes, loss calculations, single training steps
- **Requirements**: CPU with tiny batches (2-3 samples)
- **When to Run**: Before push, on pull requests

#### Tier 3: Integration Tests (10-60 seconds per test)

- **Purpose**: Verify components work together in realistic workflows
- **Scope**: Mini training loops (2-3 epochs), end-to-end pipelines
- **Requirements**: CPU or GPU optional, mini datasets (10-20 images)
- **When to Run**: CI pipeline, before merging

#### Tier 4: Smoke Tests (5-15 minutes per test)

- **Purpose**: Catch GPU-specific issues and performance regressions
- **Scope**: Real GPU training, memory usage validation, quality checks
- **Requirements**: GPU required
- **When to Run**: Manually, weekly, before releases

### Running Tests

```bash
# Fast feedback during development (< 10 seconds total)
pytest -m unit

# Pre-commit validation (< 1 minute)
pytest -m "unit or component"

# CI pipeline - all except smoke tests (< 5 minutes)
pytest -m "not smoke"

# Full validation with GPU (weekly/manual)
pytest -m smoke

# Run all tests
pytest

# Run tests for specific module
pytest tests/utils/
pytest tests/experiments/classifier/

# Run with coverage report
pytest --cov=src --cov-report=html

# Run with verbose output
pytest -v -s

# Run specific test file
pytest tests/utils/test_config.py

# Run tests matching pattern
pytest -k "test_model"
```

### Test Organization

Tests mirror the `src/` directory structure for easy navigation:

```
tests/
├── conftest.py              # Shared fixtures and configuration
├── fixtures/                # Test data and configurations
│   ├── configs/            # Sample config files
│   └── mock_data/          # Mock datasets (auto-generated)
├── base/                    # Tests for src/base/
├── experiments/             # Tests for src/experiments/
│   ├── classifier/
│   ├── diffusion/
│   ├── sample_selection/
│   └── gan/
└── utils/                   # Tests for src/utils/
    └── data/                # Tests for src/utils/data/
```

### Writing New Tests

When adding new code, follow these guidelines:

1. **Mirror the structure**: Place tests in `tests/` mirroring the `src/` path
2. **Use appropriate markers**: Tag tests with `@pytest.mark.unit`, `@pytest.mark.component`, etc.
3. **Start with unit tests**: Write fast unit tests first, then component tests
4. **Use fixtures**: Leverage shared fixtures from `conftest.py`
5. **Keep tests fast**: Unit tests < 100ms, component tests < 5s
6. **Test on CPU**: Ensure tests work without GPU (use `device_cpu` fixture)

Example test structure:

```python
import pytest
import torch

@pytest.mark.unit
def test_model_instantiation():
    """Unit test: Fast, no GPU required."""
    from src.experiments.classifier.models import ResNet50
    model = ResNet50(num_classes=2)
    assert model is not None

@pytest.mark.component
def test_model_forward_pass(device_cpu, mock_batch_tensor):
    """Component test: Small data, single forward pass."""
    from src.experiments.classifier.models import ResNet50
    model = ResNet50(num_classes=2).to(device_cpu)
    output = model(mock_batch_tensor.to(device_cpu))
    assert output.shape == (2, 2)  # batch_size=2, num_classes=2

@pytest.mark.integration
def test_training_loop(tmp_output_dir, mock_dataset_small):
    """Integration test: Mini training loop."""
    # Test 2-3 epochs with small dataset
    pass
```

### Available Fixtures

See [tests/conftest.py](tests/conftest.py) for all available fixtures:

- **Device fixtures**: `device_cpu`, `device_gpu`, `device_auto`
- **Data fixtures**: `mock_image_tensor`, `mock_batch_tensor`, `mock_dataset_small`, `mock_dataset_medium`
- **Directory fixtures**: `tmp_output_dir`, `tmp_data_dir`
- **Config fixtures**: `mock_config_classifier`, `mock_config_diffusion`, `mock_config_gan`

### Continuous Integration

Our CI pipeline runs tests in stages:

1. **Fast Check** (< 30s): Unit tests only
2. **Standard Check** (< 5min): Unit + Component + Integration tests
3. **Full Check** (manual): All tests including smoke tests on GPU

### Test Coverage

We prioritize coverage for:

- ✅ All base classes and interfaces (100% coverage goal)
- ✅ Configuration loading and CLI parsing
- ✅ Data transformations and loading
- ✅ Model instantiation and forward passes
- 🎯 Training loops and optimization logic
- 🎯 Metrics and evaluation code

## Project Status

**Current Phase**: Phase 1 - Project Foundation  
**Completed Steps**: 3/46  
**Last Updated**: 2026-02-10

This project is undergoing active refactoring according to the plan in [docs/research/refactor.md](docs/research/refactor.md).

### Recently Completed

- ✅ Step 1: Initial Project Setup
- ✅ Step 2: Base Directory Structure
- ✅ Step 3: Test Infrastructure Setup

## Research Workflow

1. **Generate Synthetic Data** (optional): Train diffusion model to generate synthetic images
2. **Select Quality Samples** (optional): Filter generated images using sample selection to keep only realistic samples
3. **Train Baseline Classifier**: Train on real data only
4. **Train with Synthetic Augmentation**: Train on real + selected synthetic data
5. **Evaluate Models**: Run evaluate mode to generate per-class metrics and comparison reports
6. **Summarize Results**: Aggregate evaluation reports across experiments into comparison tables
7. **Compare Results**: Analyze performance differences using built-in tools

```bash
# Run the full synthetic augmentation research pipeline
# (config defaults to configs/pipeline.yaml; pass a path to override)
python -m scripts.run_pipeline [configs/pipeline.yaml]

# Aggregate selection-eval reports across experiments
python -m src.experiments.sample_selection.evaluation_report
```

### Organizing Experiments: Series and Campaigns

Research outputs are organized so that a folder can be moved (e.g. to an archive drive) and still be understood on its own. They live under `work/`, which is gitignored: this repository is public, and `work/` holds results, local paths and patient-derived image paths. `outputs/` stays the default, throwaway destination for ad-hoc runs and the example configs. Anything that belongs to a research question goes under `work/`.

There are three levels:

| Level        | Definition                                                                                               | Example                                         |
| ------------ | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| **Series**   | A line of research: campaigns that ask related questions and share inputs                                | `work/anomaly-detection/`                       |
| **Campaign** | The set of runs that answers one question and is analyzed together (one README, one set of paired tests) | `01-frozen-sweep`: 12 conditions × 10 splits    |
| **Run**      | One execution of one config (one method, one split, one seed)                                            | `runs/split0/ad-frozen/ad-knn-rn50__all/seed0/` |

Layout:

```text
work/<series>/
├── README.md                 # purpose of the series + ledger of its campaigns
├── shared/                   # inputs shared by the series' campaigns (never results)
│   ├── splits/               # e.g. derived split files
│   └── cache/                # regenerable caches (e.g. frozen features)
└── <NN>-<campaign>/
    ├── README.md             # question, design, inputs, how to run, commit, results
    ├── configs/              # campaign definition + the exact per-run configs
    ├── runs/                 # run outputs: split{N}/<family>/<experiment>/seed{S}/
    └── reports/              # campaign-level tables, statistical tests, figures
```

Rules:

- **Where things go.**
  - Inputs that other series also use stay **outside** the series: raw images, the binary CV splits, and other series' results such as classifier baselines.
  - Inputs and caches shared only within one series go in `<series>/shared/`.
  - Everything that belongs to one campaign goes inside that campaign's folder.
- **Paths.**
  - Inside a campaign, paths are written relative to the campaign folder, e.g. `runs/...`.
  - Paths to the series' shared inputs go through `../shared/...`.
  - Paths outside the series may change when the folder moves. That is accepted, but they must be recorded in the campaign README.
- **Moving.** Move a whole series as a unit. A single campaign depends on `../shared/`, so it should not be moved out of its series alone.
  - A series may already exist at the archive location (e.g. its older results were archived there first). New campaigns then run in a working copy of the series under `work/`, and the working copy is merged into the archived series when it closes, instead of being moved with `mv`.
  - In the working copy, folders that exist only in the archive (e.g. `legacy/`, `shared/models/`) may be symlinks to it. Campaign paths such as `../legacy/...` and `../shared/...` then resolve the same before and after the merge.
  - Merge without overwriting: exclude those symlinks and the working copy's README, copy the rest into the archived series, and delete the working copy only after their file counts and hashes match (on a mismatch, keep it and investigate).
  - Keep one ledger: the archived series' README. The working copy's README only points to it and describes the working copy.
- **Naming.**
  - Series and campaigns use kebab-case.
  - Campaign names start with a two-digit number in execution order (`00-pilot`, `01-frozen-sweep`, …).
- **Run layout.** `runs/` keeps the `split{N}/<family>/<experiment>/seed{S}/` structure, so `cross_split_report.load_per_split_results(base_dir="<campaign>/runs", family=...)` reads it unchanged.
- **READMEs.**
  - Series README: what the series is about, plus a ledger of its campaigns (question, date, commit, outcome).
  - Campaign README: the question; the design; every input outside the campaign (paths plus split-file hashes); the exact commands; the git commit; a short results summary.
- **Scope.** This applies to campaigns started from 2026-10 onward. Earlier output trees keep their original layout and are not migrated.

#### Running a campaign

A campaign is defined by `configs/base.yaml` (one full experiment config with campaign-relative paths) and `configs/sweep.yaml`.

The sweep combines named override bundles along one or more axes; the Cartesian product of the axes gives the conditions. Each condition is then run for every split and seed. The sweep fields are:

| Field           | Meaning                                                                        |
| --------------- | ------------------------------------------------------------------------------ |
| `base_config`   | The base config file, relative to `configs/`                                   |
| `family`        | The `<family>` level of `runs/split{N}/<family>/<experiment>/seed{S}/`         |
| `done_marker`   | A file whose existence means a run is complete, e.g. `reports/evaluation.json` |
| `path_keys`     | Config keys whose values are paths; a value may contain `{split}`, `{seed}`    |
| `splits`        | `key`, `template` (with `{split}`; may also name axes), `indices`              |
| `seeds`         | `key`, `values`                                                                |
| `name_template` | E.g. `ad-{method}-{backbone}__{pool}`; its fields must match the axes          |
| `axes`          | Per axis, value name → `{dotted.key: value}` overrides                         |

One field is optional: `remove_after_done`, a list of glob patterns relative to a run's output dir (e.g. `[checkpoints/best_model.pth, checkpoints/checkpoint_epoch_*.pth]`). Right after a run succeeds and its done marker exists, the driver deletes the regular files these patterns match inside the run's output dir, never the done marker, directories or symbolic links. Each file's size and SHA-256 are taken before deletion and appended to `<campaign>/reports/removed_files.csv`; a file that cannot be removed is logged and left in place, and the other files are still removed. Selected runs skipped as done are cleaned the same way, so a run whose cleanup was interrupted (or a sweep that adds the field later) is handled by the next invocation. Use it for files that nothing downstream reads, to keep the storage peak of a long sweep down. A failed run keeps all its files.

```bash
# Write every per-run config to configs/runs/<condition>/split{N}_seed{S}.yaml, run nothing
python -m scripts.run_campaign work/<series>/<NN>-<campaign> --expand-only

# Run (completed runs are skipped, so an interrupted campaign resumes)
python -m scripts.run_campaign work/<series>/<NN>-<campaign> [--only SUBSTRING] [--jobs N] [--force]

# Run another sweep file in configs/ (a campaign with several stages)
python -m scripts.run_campaign work/<series>/<NN>-<campaign> --sweep sweep-train.yaml
```

How the driver handles configs and paths:

- The stored per-run configs keep campaign-relative paths.
- Only at run time does the driver resolve `output.base_dir` and the `path_keys` against the campaign folder. It then runs `python -m src.main` from the repository root.
- Override keys must exist in the base config (typos are rejected).
- The driver alone sets the split key, the seed key and `output.base_dir`.
- The split key is always resolved as a path, even if `path_keys` omits it.
- In a `path_keys` value, `{split}` and `{seed}` are replaced by each run's split index and seed. This lets a later stage use per-run outputs of an earlier one, e.g. `runs/split{split}/clf/<experiment>/seed{seed}/checkpoints/best_model.pth`.
- The `splits.template` may also name axes, e.g. `../shared/splits-kctc/cv_binary_ad_split{split}_k{k}_d{draw}.json`. Each axis field is replaced by the condition's value name on that axis, so the conditions of one sweep can read different split files. Only plain `{name}` fields are allowed, and each must be `split` or an axis.
- **Several stages.**
  - A campaign may have several sweep files in `configs/`, named `sweep*.yaml` (e.g. `sweep-train.yaml`, then `sweep.yaml`); `--sweep` selects one.
  - Condition names must be unique across a campaign's sweep files, because the stored per-run configs are kept under `configs/runs/<condition>/`. The driver checks this against the other `sweep*.yaml` files and stops before writing anything if a name is shared.
- **Stored configs are records.**
  - The stored config of a completed run is never overwritten, because it records what actually ran.
  - If the sweep or base config changes so that a completed run would now expand differently, the driver reports it as `STALE`. It exits with a non-zero code when a stale run is within the `--only` selection; stale runs outside it are only warned about.
  - To redo a run under the new definition, use `--force`. Only the configs of the runs actually being re-run are overwritten; `--expand-only --force` overwrites nothing.
  - Before a forced re-run, the run's old done marker is removed (its other outputs are kept). If the re-run fails, the run counts as unfinished and is retried by the next normal invocation; it is not skipped as complete with old results.
- `--jobs N` runs N experiments at once on the same GPU. GPU-heavy runs (e.g. PatchCore) can then fail with CUDA out-of-memory at start-up. A failed run's error and its log folder appear in the driver output, and re-running the same command retries only the unfinished runs (use `--jobs 1` if needed).

## Docker Usage

The project also supports Docker for consistent environments:

```bash
cd ai-gen-image-stats

# Build the docker image
docker build -t kktsuji/nvidia-cuda12.8.1-cudnn-runtime-ubuntu24.04 .

# Run training
docker run --rm -it --gpus all --network=host \
  -v $PWD:/work -w /work \
  --user $(id -u):$(id -g) \
  kktsuji/nvidia-cuda12.8.1-cudnn-runtime-ubuntu24.04 \
  python3 -m src.main configs/diffusion.yaml
```
