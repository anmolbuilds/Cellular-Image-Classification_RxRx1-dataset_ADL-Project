# RxRx1: Classifying Genetic Perturbations from Cell Images

**Advanced Deep Learning course project, Anmol Raj**

I built a deep learning pipeline for the [RxRx1 / Recursion Cellular Image Classification](https://www.kaggle.com/competitions/recursion-cellular-image-classification) dataset. Each sample is a six-channel fluorescence microscopy image of human cells, and the task is to predict which of **1,108 siRNAs** (gene knockdowns) was applied to the well. My final system, a 512 px EfficientNet-B2 plus four cell-type specialists with plate-structure post-processing, reaches **89.1% accuracy on held-out experiments**.

![Pipeline overview](reports/figures/pipeline.png)

## Headline results

All numbers are accuracy on my validation set: four complete experiments that the models never saw during training (one per cell type, 4,430 wells).

| System | Raw model | After post-processing |
|:--|--:|--:|
| Best 256 px comparison model (EfficientNet-B0) | 22.5% | 63.7% |
| Final EfficientNet-B2, 512 px | 57.8% | 86.1% |
| **Final model + 4 cell-type specialists (ensemble)** | **60.2%** | **89.1%** |

"Raw" is the model's own argmax (both sites, 8x test-time augmentation). "After post-processing" adds the plate-group mask and Hungarian matching described below.

## The problem

Recursion Pharmaceuticals released RxRx1 as a NeurIPS 2019 competition. Cells are grown in 384-well plates, one siRNA is applied per well, and each well is imaged at two sites with six fluorescent stains (nucleus, ER, actin, nucleoli, mitochondria, Golgi). There are four cell types:

| Cell type | Train wells | Test wells | Train experiments | Test experiments |
|:--|--:|--:|--:|--:|
| HEPG2 | 7,750 | 4,429 | 7 | 4 |
| HUVEC | 17,689 | 8,847 | 16 | 8 |
| RPE | 7,754 | 4,418 | 7 | 4 |
| U2OS | 3,324 | 2,205 | 3 | 2 |

What makes it hard:

* **1,108 classes** with roughly 30 training wells each.
* **Strong batch effects.** Images from different experiments differ more in brightness and texture than images of different siRNAs do, and the test set consists of experiments the model has never seen.
* **Subtle phenotypes.** Many knockdowns produce little visible change.

![Batch effect between experiments](reports/figures/eda_batch_effect.png)

## My approach

### 1. Validation that mimics the test set
I hold out the last training experiment of each cell type (HEPG2-07, HUVEC-16, RPE-07, U2OS-03) as whole experiments, so validation measures generalisation to new batches exactly like the test set. Anything learned from plate structure is computed only from the remaining training experiments, so the post-processing cannot leak validation labels.

### 2. Batch-effect handling: per-plate normalisation
Every image is standardised channel-by-channel with the mean and standard deviation of its own plate. I compared this against global constants, per-image standardisation and negative-control statistics; per-plate statistics over all wells worked best (see the ablation).

### 3. Control wells as extra classes
Each plate also contains positive and negative control wells, including in the test set. I add them as 31 extra supervised classes (1,139 outputs in total). This gives the network more data per plate and helps it learn what is batch noise versus real phenotype.

### 4. Model
* **Backbone:** ImageNet-pretrained CNNs from `timm`, with the RGB stem adapted to six input channels.
* **Head:** a 512-d embedding followed by either a softmax classifier or an ArcFace (additive angular margin) head, with optional cell-type FiLM conditioning of the pooled features.
* **Augmentation:** random resized crops, the 8 dihedral transforms (cells have no canonical orientation), random site sampling and per-channel intensity jitter.
* **Training:** AdamW, warm-up plus cosine schedule, mixed precision (bf16), gradient clipping. Runs resume automatically after an interruption.

### 5. Inference
Predictions are averaged over both imaging sites and 8 dihedral test-time augmentations.

### 6. Plate-structure post-processing
I verified on the training metadata that the 1,108 siRNAs fall into **4 fixed groups of 277**. Every plate holds exactly one group, and each siRNA in that group appears exactly once on the plate. Only the assignment of groups to plates changes between experiments. I use this in two steps:

1. **Plate-group mask.** For each new experiment, I try all 24 group-to-plate assignments and pick the one the model's probabilities support best (it was correct for 100% of validation plates), then zero out siRNAs that cannot be on that plate.
2. **Hungarian matching.** Within each plate I solve a one-to-one assignment of wells to siRNAs with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`), so no siRNA is predicted twice.

This is the single biggest gain in the project, turning 57.8% into 86.1% for the final model.

### 7. Final model, specialists and ensemble
The final model is EfficientNet-B2 at full 512 px resolution, trained for 30 epochs with the full recipe (~124 min). I then fine-tuned one **specialist per cell type** from it for 8 epochs each and ensembled the general model with the four specialists.

## Results

### Model comparison (256 px, 12 epochs, same recipe)

| Model | Params (M) | Train time (min) | Raw | After post-processing |
|:--|--:|--:|--:|--:|
| ResNet-50 | 25.2 | 6.4 | 24.5% | 59.2% |
| DenseNet-121 | 8.1 | 9.1 | 23.8% | 60.3% |
| EfficientNet-B0 | 5.3 | 6.5 | 22.5% | 63.7% |
| EfficientNet-B2 | 9.0 | 7.5 | 25.4% | 63.1% |
| ConvNeXt-Tiny | 28.8 | 8.4 | **31.4%** | 62.6% |

ConvNeXt-Tiny had the best raw accuracy, but after post-processing all five backbones landed between 59% and 64%. I chose EfficientNet-B2 for the final model as the best balance of accuracy, size and speed at 512 px.

![Model comparison](reports/figures/model_comparison.png)

### Training ablation (cumulative, EfficientNet-B2, 256 px)

| Step | Raw | After post-processing | Change (post-processed) |
|:--|--:|--:|--:|
| Plain: global norm, softmax, no controls, no aug | 24.5% | 53.4% | |
| + per-plate normalisation | 32.1% | 61.0% | +7.7 pp |
| + control wells as extra classes | 36.4% | 66.7% | +5.7 pp |
| + augmentation | 26.1% | **68.3%** | +1.6 pp |
| + ArcFace head | 21.9% | 60.0% | −8.3 pp |
| + cell-type FiLM | 24.2% | 62.6% | +2.6 pp |

Per-plate normalisation and the control classes gave the clearest gains (about 8 and 5 points). Augmentation added about 2 points after post-processing, even though it lowered raw accuracy in this short 12-epoch schedule. ArcFace and FiLM did not help in this setting.

![Training ablation](reports/figures/ablation_training.png)

### Normalisation variants

| Normalisation | Raw | After post-processing |
|:--|--:|--:|
| Per-plate (all wells) | 24.2% | **62.6%** |
| Per-plate (negative controls only) | 18.6% | 48.6% |
| Per-image | 19.7% | 59.4% |

### Inference ablation (final 512 px model)

| Inference step | Accuracy | Change |
|:--|--:|--:|
| 1 site | 51.2% | |
| + both sites | 56.4% | +5.2 pp |
| + 8x TTA | 57.8% | +1.3 pp |
| + plate-group mask | 69.9% | +12.2 pp |
| + Hungarian matching | **86.1%** | +16.1 pp |

![Inference ablation](reports/figures/ablation_inference.png)

### Per cell type (after post-processing)

| Cell type | Final model | Specialist alone | Ensemble |
|:--|--:|--:|--:|
| HUVEC | 98.2% | 98.7% | 98.2% |
| HEPG2 | 88.9% | 90.4% | 90.6% |
| RPE | 85.8% | 87.6% | 88.3% |
| U2OS | 71.4% | 80.4% | 79.3% |
| **All** | **86.1%** | | **89.1%** |

HUVEC, with by far the most training experiments, is almost solved. U2OS, with only three training experiments, is the hardest and benefits most from a dedicated specialist.

![Per cell type](reports/figures/per_celltype.png)

## Repository layout

```
rxrx/                    core library
  io.py                  reading the dataset from a folder, zip or pre-decoded cache
  data.py                metadata, normalisation, controls, dataset and augmentation
  model.py               6-channel timm backbone, FiLM, softmax / ArcFace heads
  engine.py              training loop, resume, evaluation of every inference variant
  infer.py               two-site + dihedral TTA prediction
  leak.py                plate-group discovery, group mask and Hungarian matching
  submit.py              ensembling and Kaggle submission file
  config.py              hyper-parameters, profiles and the registry of all experiments
scripts/
  download_kaggle.sh     dataset download and verification via the Kaggle API
  check_images.py        checks for missing or corrupt images
  build_cache.py         builds a uint8 memmap image cache at 256 / 512 px
  make_figures.py        all figures and tables in reports/ from the run results
  build_report.py        generates the report (.docx) and slides (.pptx)
  make_synthetic.py      tiny fake dataset for CPU smoke tests
run_experiments.py       runs the comparison, ablation, final model and specialists
RxRx1_pipeline.ipynb     end-to-end notebook I used on the GPU server, with outputs
reports/                 report, slides, figures and tables
runs/<run>/              config.json, log.csv (per epoch), results.json, val_predictions.csv
logs/                    training logs from the server
```

Model checkpoints, the dataset and the image cache are not included because of their size.

## Reproducing

Requirements: Python 3.10+, a CUDA GPU (the profiles fit in about 30 GB with bf16), and a Kaggle account that has accepted the competition rules.

```bash
pip install -r requirements.txt

# data (needs ~/.kaggle/kaggle.json or kaggle.json in this folder)
bash scripts/download_kaggle.sh data
python scripts/check_images.py --data data
python scripts/build_cache.py --data data --cache cache --size 256 --workers 16
python scripts/build_cache.py --data data --cache cache --size 512 --workers 16

# experiments
python run_experiments.py --data data --cache cache --group comparison              # 5 backbones
python run_experiments.py --data data --cache cache --group ablation normalisation  # ablation + normalisation
python run_experiments.py --data data --cache cache --final efficientnet_b2 --specialists

# figures, tables, report and slides
python scripts/make_figures.py --data data --runs runs --out reports
python scripts/build_report.py --runs runs --reports reports --author "Anmol Raj"
```

Comparison and ablation runs use the `quick` profile (256 px, 12 epochs); the final model uses `full` (512 px, 30 epochs). An interrupted run resumes from `runs/<run>/last.pt` when the same command is started again. If you run out of GPU memory, lower `batch_size` in `PROFILES` in `rxrx/config.py`.

To check the whole pipeline without the full dataset, I wrote a synthetic-data smoke test that runs on CPU:

```bash
python scripts/make_synthetic.py /tmp/synth
python run_experiments.py --data /tmp/synth --out /tmp/runs_smoke --profile smoke --group comparison \
  --override '{"val_experiments": ["HEPG2-02","HUVEC-02","RPE-02","U2OS-02"], "max_steps_per_epoch": 5}'
```

## Limitations and next steps

* I evaluated on held-out training experiments only and did not submit to the Kaggle leaderboard, so there is no official test score.
* The ablation runs are single-seed at 256 px and 12 epochs. ArcFace and FiLM may behave differently with longer training at full resolution, which is the setting the final model used.
* Natural extensions: larger backbones at 512 px, multi-seed runs for error bars, pseudo-labelling the test experiments, and using the control wells for explicit batch correction.

## Documents

* Full report: [`reports/RxRx1_report.docx`](reports/RxRx1_report.docx)
* Slides: [`reports/RxRx1_slides.pptx`](reports/RxRx1_slides.pptx)

## Acknowledgements

The RxRx1 dataset is provided by Recursion Pharmaceuticals under its own license and is not redistributed here. Pretrained backbones come from [timm](https://github.com/huggingface/pytorch-image-models).
