# Multimodal Image-to-Text-to-Audio

A multimodal deep learning project on **VizWiz-Captions**, designed to turn everyday images into English spoken descriptions. The project explores how visual representations, language generation and transfer learning affect image-captioning quality, with accessibility for people who are blind or have low vision as the motivating use case.

The approach progresses from a compact **CNN–LSTM trained from scratch** to a spatial **CNN–Transformer**, and finally to **BLIP Large adapted with LoRA**. A text-to-speech module completes the pipeline.

> Academic project for an advanced deep learning course. This README documents the experiments in the `main` branch; it is not a description of the separate experimental branch.

## Overview

```mermaid
flowchart LR
    A["Input image"] --> B["Visual encoder"]
    B --> C["Autoregressive text decoder"]
    C --> D["English caption"]
    D --> E["gTTS"]
    E --> F["MP3 audio"]
```

**Research questions**

- How far can a small image-captioning model trained from scratch learn meaningful visual–textual associations?
- Does stronger visual conditioning or cross-attention improve caption generation?
- Can a pretrained vision–language model be adapted efficiently without updating its full parameter set?

## 1. Dataset and preprocessing

[**VizWiz-Captions**](https://vizwiz.org/tasks-and-datasets/image-captioning/) contains real-world photographs taken by people who are blind, each annotated with multiple English descriptions. Unlike curated image datasets, VizWiz includes blur, unusual viewpoints, poorly framed objects, text-heavy content and images that cannot be reliably described.

| Split | Annotated images | Original captions in supplied files | Captions after filtering |
| --- | ---: | ---: | ---: |
| Training | 23,431 | 117,155 | 113,987 |
| Validation | 7,750 | 38,750 | 37,786 |
| Test | 8,000 | Not publicly provided in the supplied JSON | — |

The dataset audit found 523 additional training JPEGs not referenced by the annotations. Only referenced images were used. All referenced training and validation images were present; no duplicate image IDs, orphan annotations or image-ID overlap between splits were found. Approximately 63% of training images were flagged as containing text.

### Caption preprocessing

- Remove annotations marked `is_rejected`, while retaining valid predefined quality-related captions (`is_precanned`).
- Lowercase and tokenize captions for the from-scratch models.
- Build the vocabulary exclusively from training captions, retaining words occurring at least five times.
- Add `<PAD>`, `<SOS>`, `<EOS>` and `<UNK>`; truncate sequences to 32 tokens including the start and end tokens.
- Store all valid references per image. During training, sample one reference per image per epoch; during loss evaluation, use the first valid reference. Generation metrics use all valid validation references.

| Vocabulary statistic | Value |
| --- | ---: |
| Unique training words before filtering | 17,330 |
| Vocabulary size including special tokens | 7,042 |
| Unknown token rate (train / validation) | 1.38% / 1.95% |
| Truncated captions (train / validation) | 0.66% / 0.63% |

For the from-scratch models, images are converted to RGB, corrected for EXIF orientation, resized with aspect-ratio-preserving padding to 224 × 224 pixels, and normalized using ImageNet statistics. BLIP instead uses its own pretrained image processor (384 × 384) and tokenizer, with a maximum training text length of 48 tokens.

### Shared training setup

From-scratch captioning uses teacher forcing and next-token cross-entropy, ignoring padding targets. Captions are dynamically padded within batches. Training uses mixed precision on CUDA, gradient clipping (1.0), early stopping with patience 3 for the initial runs, and checkpoint selection by validation loss. Inference is autoregressive: generation starts from a start token and ends at an end token or the length limit.

## 2. From-scratch architectures

Training a model from scratch establishes a controlled baseline and makes the limitations of learned visual features and language generation visible before introducing pretrained knowledge.

### M1 — CNN–LSTM baseline

A four-block CNN (32 → 64 → 128 → 256 channels) extracts visual features. Global average pooling and a linear projection produce a 256-dimensional embedding, which initializes the hidden and cell states of a single-layer LSTM. The LSTM predicts successive words from the 7,042-token vocabulary.

A CNN provides spatial feature extraction; an LSTM is a compact sequential decoder that offers a straightforward starting point for autoregressive generation.

**Observed limitation:** despite the validation loss falling to 3.1793, greedy decoding produced only **11 unique descriptions across 7,750 images**. The most frequent sentence appeared 3,155 times although it occurred just twice in the training captions. Fluent text and decreasing loss were not enough to establish good visual grounding.

To investigate this behavior, we analyzed cosine similarities and PCA of 512 visual embeddings, measured the loss after shuffling images or zeroing their features, and compared greedy decoding with Top-K sampling. Sampling increased diversity substantially (80.66–82.62% on the 512-image subset), but examples showed that more diverse captions were not necessarily more accurate.

### M1.1 — Improved residual CNN–LSTM

Three modifications address the baseline's limitations:

- Residual convolutional blocks improve feature learning and gradient flow.
- A 2 × 2 adaptive pooling layer preserves coarse spatial structure instead of reducing every feature map to a single value.
- Continuous visual conditioning concatenates the image embedding with each word embedding, rather than relying solely on the initial LSTM states.

| Visual diagnostic (512-image subset) | M1 | M1.1 |
| --- | ---: | ---: |
| Mean pairwise cosine similarity | 0.6960 | 0.2663 |
| Variance explained by first two PCA components | 95.81% | 49.79% |
| Loss increase when image features are shuffled | 1.63% | 5.88% |
| Loss increase with zero visual features | 4.79% | 3.56% |

![Improved model visual feature analysis](assets/improved_visual_features.png)

The revised model generated 261 unique captions (3.37% diversity) and was more sensitive to image–caption misalignment. However, its CIDEr decreased and the fraction of generated captions containing unknown words increased. This is a partial improvement, not a complete solution.

### M2 — CNN–Transformer

To retain spatial information and use attention directly, the residual CNN outputs a 14 × 14 feature grid, converted into **196 visual tokens of dimension 256** with learned spatial position embeddings.

The decoder comprises two Transformer layers with eight attention heads, a 1,024-dimensional feed-forward network and sinusoidal text position encodings. Masked self-attention models relationships between preceding words; cross-attention allows each text position to attend to visual tokens.

The model was first trained for ten epochs, then resumed to thirty epochs. Longer training improved CIDEr and caption diversity, but repetitions and `<UNK>` sequences remained a major limitation. At 30 epochs, 17.90% of captions reached the maximum generated length and 35.42% of generated tokens were `<UNK>`.

### Training configurations

| Configuration | M1 | M1.1 | M2 |
| --- | ---: | ---: | ---: |
| Total / trainable parameters | 4,725,154 | 6,021,410 | 7,062,818 |
| Batch size | 64 | 64 | 64 |
| Optimizer | Adam | Adam | AdamW |
| Learning rate | 0.001 | 0.001 | 0.0003 |
| Dropout | 0.3 | 0.3 | 0.3 |
| Epochs | 10 | 10 | 10 → 30 |

The architectures and learning rates differ, so this is a comparison of experimental configurations rather than a single-variable ablation.

## 3. Transfer learning — BLIP Large + LoRA

The from-scratch experiments motivate the use of pretrained vision–language representations. We selected [Salesforce BLIP Large](https://huggingface.co/Salesforce/blip-image-captioning-large) and first inspected zero-shot caption predictions on representative validation images. Pretraining provided richer visual–textual associations, but errors on blurry images and domain-specific objects showed the need for adaptation to VizWiz.

### Architecture

```mermaid
flowchart LR
    I["384 × 384 RGB image"] --> V["ViT-L vision encoder<br/>24 layers — frozen"]
    V --> F["577 × 1024 visual features"]
    F --> D["Text decoder<br/>12 Transformer layers"]
    L["LoRA adapters<br/>query and value projections"] -. "trainable updates" .-> D
    D --> T["Generated caption"]
```

| Component | Configuration | Original parameters |
| --- | --- | ---: |
| Vision encoder | 16 × 16 patches, 24 layers, 16 heads, hidden size 1,024 | 303,690,752 |
| Text decoder | 12 layers, 12 heads, hidden size 768 | 142,599,740 |
| Pretrained BLIP Large | Encoder + decoder | 446,290,492 |

The vision encoder produces 576 patch representations and one class-token representation. The text decoder uses masked self-attention and visual cross-attention to generate captions.

### Parameter-efficient fine-tuning

Instead of updating the entire pretrained network, we use **Low-Rank Adaptation (LoRA)** on the query and value projections in the text decoder's self-attention and cross-attention layers. All original BLIP weights are frozen, including the complete visual encoder.

For a frozen projection matrix `W`, LoRA learns two smaller matrices `A` and `B`:

```
W_effective = W + (alpha / r) × B × A
A: r × d_in
B: d_out × r
```

| LoRA configuration | Value |
| --- | ---: |
| Rank (r) | 16 |
| Scaling factor (alpha) | 32 |
| Adapter dropout | 0.05 |
| Target modules | query, value |
| Trainable parameters | 1,228,800 |
| Frozen parameters | 446,290,492 |
| Total parameters with adapters | 447,519,292 |
| Trainable fraction | **0.2746%** |
| Adapter weight file | 4.70 MiB |

Only the low-rank updates are optimized; the original weights retain their pretrained knowledge. For deployment, the learned updates can be merged into the corresponding original projections.

### Fine-tuning results

We used AdamW (learning rate 0.0001, weight decay 0.01), an effective batch size of 32 and three epochs. Frozen visual features were cached in FP16 so the decoder could be adapted without recomputing the vision encoder at every training step.

| Stage | Training loss | Validation loss |
| --- | ---: | ---: |
| Pretrained model | — | 4.4437 |
| Epoch 1 | 2.9723 | 2.7355 |
| Epoch 2 | 2.7524 | 2.6787 |
| Epoch 3 | 2.7050 | **2.6455** |

![BLIP Large validation and training loss curves during LoRA fine-tuning](assets/blip_lora_learning_curves.png)

The validation loss decreased by **40.47%** relative to the pretrained starting point. This demonstrates adaptation under the selected loss protocol, but does not by itself establish an improvement in every generation metric. A full zero-shot metric evaluation was not performed.

## 4. Evaluation and results

Captioning is a generation task: multiple different descriptions can be correct for the same image. We evaluate one prediction per image against all retained human references using PTB tokenization and COCO caption evaluation (BLEU, METEOR and CIDEr), complemented by qualitative analysis and caption diversity.

All numerical captioning scores below use the **7,750-image validation split with 37,786 retained references**, not the hidden-label test split. Diversity is the proportion of unique generated caption strings.

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | CIDEr | Diversity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 — CNN–LSTM | **0.4858** | 0.2879 | 0.2121 | 0.1721 | 0.1243 | 0.6465 | 0.14% |
| M1.1 — Improved CNN–LSTM | 0.4843 | **0.3083** | 0.2171 | 0.1671 | **0.1320** | 0.6145 | 3.37% |
| M2 — Transformer (10 epochs) | 0.3342 | 0.1999 | 0.1415 | 0.1089 | 0.1004 | 0.6218 | 2.66% |
| M2 — Transformer (30 epochs) | 0.3740 | 0.2518 | 0.1828 | 0.1435 | 0.1261 | **0.8093** | 19.72% |
| BLIP–LoRA (beam size 5) | 0.4082 | 0.2832 | **0.2267** | **0.1980** | — | 0.5023 | 54.00% |
| BLIP–LoRA (greedy) | 0.4290 | 0.2155 | 0.1313 | 0.0956 | — | 0.1073 | **83.26%** |

Scores are reported on their original numeric scale (not multiplied by 100). METEOR for BLIP is omitted because the evaluation backend failed. Historical 10-epoch Transformer and beam-search statistics were preserved in the experiment logs; some notebook output cells were subsequently rerun for the extended and greedy experiments.

**Key findings**

- The residual architecture and continuous conditioning improved visual discrimination, but not every captioning metric.
- Extending Transformer training from 10 to 30 epochs increased CIDEr from 0.6218 to 0.8093 and diversity from 2.66% to 19.72%.
- BLIP–LoRA with beam search produced the highest BLEU-3 and BLEU-4 and far more varied descriptions than the from-scratch models; it did **not** achieve the highest CIDEr.
- Greedy BLIP decoding produced the highest diversity, but lower BLEU-4 and CIDEr than beam search.
- Diversity is not a measure of correctness. Repeated quality warnings, hallucinations and vocabulary coverage all affect the interpretation of automatic scores.

### Decoding trade-offs

On a fixed subset of 512 validation images, the following results were observed with the adapted BLIP model:

| Beam size | Caption diversity | Quality-warning prediction rate |
| --- | ---: | ---: |
| 1 (greedy) | 93.16% | 9.18% |
| 3 | 63.48% | 38.67% |
| 5 | 59.38% | 44.73% |

Here, the quality-warning rate counts captions beginning with the predefined warning. The full validation beam-search run produced exactly the predefined warning in 39.79% of predictions, compared with 6.43% for greedy decoding. Beam search favors higher-scoring sequences, but can overproduce frequent quality warnings. For an accessibility-oriented system, this matters as much as lexical overlap.

## 5. Computational efficiency and Green AI

Training from scratch with on-the-fly decoding of large JPEG files initially created an input bottleneck. Two caching strategies improved the experimental workflow.

| Strategy | Offline preparation | Measured benefit / cost |
| --- | --- | --- |
| Image cache (M1.1 and M2) | Resize 31,181 train/validation images once; store memory-mapped RGB uint8 arrays | 4.37 GiB; 14.78 min preparation; 290.22× faster loading in a 1,000-image microbenchmark |
| Frozen BLIP feature cache | Store 577 × 1,024 FP16 features for each image | 34.32 GiB; 24.84 min extraction; avoids repeated vision encoder passes |
| LoRA | Update only low-rank decoder matrices | 0.2746% of parameters trainable; 4.70 MiB adapter weights |

The cached BLIP training path produced identical logits and loss to the direct path in a numerical check. Cached and direct generation also yielded identical captions on six sampled images.

| Training experiment | Recorded training time | Best validation loss |
| --- | ---: | ---: |
| M1 (10 epochs, original JPEG pipeline) | 92.57 min | 3.1793 |
| M1.1 (10 epochs, cached images) | 8.01 min | 3.1305 |
| M2 (10 epochs, cached images) | 10.63 min | 3.3683 |
| M2 (30 epochs, cached images) | 17.98 min | 3.1001 |
| BLIP–LoRA (3 epochs, cached features) | 12.05 min | 2.6455 |

The M1.1 training time excludes the one-time image cache creation. BLIP feature extraction plus fine-tuning took 36.90 min, with reported peak allocated GPU memory of 4.03 GiB during fine-tuning. These timings are recorded in Kaggle/Colab runs; architecture, hardware, runtime and cache state differ, so they are not controlled speed comparisons. The 290× figure measures cached image loading rather than full training speed. Energy or carbon emissions were not measured.

Losses across models with different tokenizers are not directly comparable.

## 6. Final image-to-text-to-audio pipeline

The final demonstration uses the adapted BLIP model, loaded from its saved weights, and generates English descriptions with deterministic beam search:

| Generation parameter | Value |
| --- | ---: |
| Number of beams | 5 |
| Maximum new tokens | 40 |
| Repetition penalty | 1.2 |
| No-repeat n-gram size | 3 |
| Sampling | Disabled |

The caption is passed to **gTTS** to create an English MP3 file, which can be played inside the notebook. The speech synthesizer is an existing service, not a model trained in this project; an internet connection is required for synthesis.

The final notebook selects 12 previously unseen test images with seed 42. Examples of actual model outputs:

| Test image | Generated caption |
| --- | --- |
| `VizWiz_test_00005238.jpg` | a person is holding a yellow gift box with a picture of a flower on it |
| `VizWiz_test_00006074.jpg` | quality issues are too severe to recognize visual content |
| `VizWiz_test_00006033.jpg` | a white box with purple lettering on top of a laptop |

See [the final demonstration notebook](experiments/6_VizWiz_Final_Model_Testing_and_Demonstration.ipynb) for displayed test images, predictions, audio playback and timing. These are qualitative results; no ground-truth test captions were available for scoring.

## 7. Repository structure

| Notebook (under `experiments/`) | Purpose |
| --- | --- |
| [1 — Exploratory data analysis](experiments/1-vizwiz-exploratory-data-analysis.ipynb) | Data integrity, annotation flags, image properties and caption statistics |
| [2a — Data preprocessing](experiments/2a-vizwiz-data-preprocessing.ipynb) | Clean captions, build vocabulary and save processed records |
| [2b — Image caching](experiments/2b-vizwiz-image-caching.ipynb) | Memory-mapped image arrays and loading benchmarks |
| [3a — CNN–LSTM from scratch](experiments/3a-cnn-lstm-from-scratch.ipynb) | Baseline training, evaluation and diagnostics |
| [3b — Improved CNN–LSTM](experiments/3b-vizwiz-improved-cnn-lstm-from-scratch.ipynb) | Residual encoder and continuous visual conditioning |
| [4 — CNN–Transformer from scratch](experiments/4_VizWiz_CNN_Transformer_From_Scratch.ipynb) | Attention-based generation, 10- and 30-epoch runs |
| [5 — BLIP and TTS](experiments/5_VizWiz_Final_Image_Captioning_and_Text_to_Speech.ipynb) | Zero-shot examples, LoRA fine-tuning, evaluation and TTS |
| [6 — Final model testing and demonstration](experiments/6_VizWiz_Final_Model_Testing_and_Demonstration.ipynb) | Inference on unseen test images and audio generation |

Notebooks retain experimental outputs, including learning curves, diagnostics and generated captions.

## 8. Getting started and reproduction

Clone the repository:

```bash
git clone https://github.com/SoAli94/MultiModal-Image-to-Text-to-Audio.git
cd MultiModal-Image-to-Text-to-Audio
```

The experiments were developed as interactive notebooks using Kaggle (1–4) and Google Colab (5–6). Dependencies include Python, PyTorch, torchvision, Pillow, NumPy, pandas, matplotlib, scikit-learn, tqdm, transformers, accelerate, PEFT, safetensors, kagglehub, pycocoevalcap and gTTS. The evaluation package's PTB tokenizer and METEOR require Java. Install packages in the corresponding runtime as indicated by notebook cells; no locked environment is supplied.

### Execution order

1. Download the [VizWiz-Captions dataset](https://vizwiz.org/tasks-and-datasets/image-captioning/) with its train, validation and test images and annotations. The notebooks originally use the Kaggle dataset `aliahmad94/vizwiz-captions`; point paths to your own accessible copy.
2. Run notebooks 1 and 2a. Persist `preprocessed/` containing the vocabulary, configuration and processed split JSON files.
3. Run notebook 2b on CPU and persist `image_cache/` containing the two image arrays and metadata. Attach the outputs of 2a and 2b as inputs when needed.
4. Run 3a, 3b and 4 on a GPU. Notebook 3a uses the original images rather than the cache. In notebook 4, preserve the ten-epoch run before continuing from the latest checkpoint to epoch 30 and rerun evaluation.
5. In Colab, enable a GPU, set the `KAGGLE_API_TOKEN` secret if using KaggleHub, and mount Google Drive. Notebook 5 downloads the image dataset and preprocessing output, then trains and saves `best_blip_lora/` and `last_blip_lora/` under `MyDrive/VizWiz_Project/`. Allow sufficient free disk space for the raw dataset and approximately 34.32 GiB of BLIP visual features.
6. Run notebook 6 once the standalone merged model and processor exist under `MyDrive/VizWiz_Project/final_blip_merged/`. For a repeated demo, load the 12 saved images from `test_demo_images/` instead of downloading the complete dataset again.

The notebooks contain environment-specific paths and persisted checkpoints. Update them to match your own environment; their presence in the repository does not imply that dataset archives, model weights or caches are included. Keep API tokens and large generated artifacts out of Git.

### Recreate the merged model from saved adapters

Notebook 6 assumes the merged model already exists. If only the best LoRA adapters from notebook 5 are available, the following setup illustrates how to reconstruct it before running inference (after mounting Drive and installing the required libraries):

```python
from pathlib import Path
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from peft import PeftModel

base_id = "Salesforce/blip-image-captioning-large"
root = Path("/content/drive/MyDrive/VizWiz_Project")
adapter_dir = root / "best_blip_lora"
final_dir = root / "final_blip_merged"

processor = BlipProcessor.from_pretrained(str(adapter_dir))
model = BlipForConditionalGeneration.from_pretrained(base_id)
model.text_decoder = PeftModel.from_pretrained(
    model.text_decoder, str(adapter_dir)
).merge_and_unload()
model.save_pretrained(str(final_dir), safe_serialization=True)
processor.save_pretrained(str(final_dir))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32
model = model.to(device=device, dtype=dtype).eval()
```

The reconstruction snippet is provided as a reproducibility aid; it has not been rerun in a fresh environment. In notebook 6, use the selected device's `DTYPE` when loading the model rather than hard-coding FP16 on CPU. CPU inference is possible, but much slower than GPU inference.

## 9. Limitations and future work

- **Visual grounding:** generated descriptions can be plausible but factually incorrect, especially for ambiguous or blurry photographs.
- **Language degeneration:** from-scratch models may repeat phrases, produce unknown words and fail to terminate early; pretrained subword tokenization reduces dependence on a fixed word-level vocabulary.
- **Quality warnings:** retaining valid predefined warnings is valuable for accessibility, but their frequency can bias generation, particularly with beam search.
- **Text recognition:** many images include printed text; OCR or a text-aware vision–language model could improve product labels and document descriptions.
- **Evaluation:** compare models with the same decoding protocol, add human evaluation of factual accuracy and informativeness, and evaluate against official test references when available.
- **Efficiency:** explore lightweight visual backbones, better adapter targeting, cache compression, and measure actual energy use and inference latency.

This prototype is a research demonstration, not a validated assistive device. Generated descriptions should not be relied on for safety-critical decisions.

## 10. References

- VizWiz: [Image Captioning — Dataset and Challenge](https://vizwiz.org/tasks-and-datasets/image-captioning/).
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), 2016.
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
- Li et al., [BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation](https://arxiv.org/abs/2201.12086), 2022.
- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), 2021.
- [COCO caption evaluation toolkit](https://github.com/salaniz/pycocoevalcap).
- [gTTS documentation](https://gtts.readthedocs.io/).
