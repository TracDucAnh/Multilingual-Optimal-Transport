# Multilingual Optimal Transport

Code for **"Transporting Concepts Across Languages: Optimal Transport Toward English-Level Performance in Multilingual LLMs"** (EMNLP 2026).

The repository aligns non-English hidden-state distributions toward a frozen English anchor at the middle transformer layers of an autoregressive LLM, using entropy-regularised Sinkhorn optimal transport. An English consistency term keeps the anchor fixed.

## Method

Training has two stages:

| Stage | What is trained | Data | Objective |
|---|---|---|---|
| **Stage 1**: English task fine-tuning | Top *N* transformer layers | SQuAD 2.0, SNLI, MMLU (English) | Causal LM loss |
| **Stage 2**: cross-lingual OT alignment | LoRA adapters on the middle-layer attention projections | FLORES-200 (100%) + OPUS-100 (10%) | L = L_LM + λ_OT·L_OT + λ_Reg·L_Reg |

Each Stage 2 step runs three forward passes through the same model:

1. English with LoRA **off**. This is the frozen anchor `h_en_frz` and produces no gradients.
2. English with LoRA **on**, producing `h_en_lora`.
3. Target language with LoRA **on**, producing `h_tgt` and the logits.

The three loss terms are:

- **L_OT**: Sinkhorn OT cost between `h_tgt` and `h_en_frz`. It uses a cosine cost, uniform marginals, a cost of 2 for padding positions and log-domain Sinkhorn. The per-layer costs are combined with learnable softmax layer weights.
- **L_Reg**: per-token squared L2 distance between `h_en_lora` and `h_en_frz`, combined with the same layer weights.
- **L_LM**: causal LM loss on the target-language branch.

## Supported backbones

| | Llama-3-8B-Instruct (main) | Qwen3.5-0.8B (paper Sec. 4.4) |
|---|---|---|
| Layers *L* | 32, standard self-attention | 24, hybrid: 6 × (3 Gated DeltaNet + 1 full-attention) |
| Stage 1: top *N* layers | 8 (layers 24–31) | 4 (layers 20–23, one native block) |
| Stage 2: aligned layers, [⌊L/4⌋, ⌊3L/4⌋) | 8–23 (16 layers) | Only the full-attention layers in [6, 18): **7, 11, 15** (counted from 0; 8, 12, 16 counted from 1) |
| LoRA targets | `self_attn.{q,k,v,o}_proj` of aligned layers | `self_attn.{q,k,v,o}_proj` of aligned layers |
| Stage 1 script | `finetune/Llama3-8B-Finetuning.py` | `finetune/Qwen3.5-0.8B-Finetuning.py` |
| Stage 2 script | `optimal_transport/Llama3-8B-OT-eng-reg.py` | `optimal_transport/Qwen3.5-0.8B-OT-eng-reg.py` |

Both backbones use the same Stage 2 hyperparameters:

| Hyperparameter | Value |
|---|---|
| λ_OT / λ_Reg | 10 / 50 |
| Sinkhorn ε / iterations K | 0.1 / 100 |
| LoRA r / α / dropout | 16 / 32 / 0.05 |
| Learning rate | 2e-5 |
| Epochs | 3 |
| Global batch / grad accum | 128 / 4 |
| Sequence length | 256 |
| OPUS-100 sampling ratio | 0.1 |
| Layer weights | Learnable (`--mean_layer false`) |

## Repository structure

```bash
Multilingual-Optimal-Transport/
├── dataloader/
│   ├── alignment_dataloader.py       <- FLORES-200 + OPUS-100 parallel pairs (Stage 2)
│   ├── downstream_dataloader.py      <- XNLI / XQuAD / MMMLU prompts (evaluation)
│   └── finetune_dataloader.py        <- SQuAD / SNLI / MMLU mixed batches (Stage 1)
├── finetune/
│   ├── Llama3-8B-Finetuning.py       <- Stage 1, Llama-3-8B-Instruct (top N=8)
│   └── Qwen3.5-0.8B-Finetuning.py    <- Stage 1, Qwen3.5-0.8B (top N=4)
├── optimal_transport/
│   ├── Llama3-8B-OT-eng-reg.py       <- Stage 2 main: L_LM + λ_OT·L_OT + λ_Reg·L_Reg (DDP)
│   ├── Llama3-8B-OT_no_L_LM.py       <- ablation: L_OT only (DDP)
│   ├── Llama3-8B-OT.py               <- ablation: L_LM + λ·L_OT (single process)
│   └── Qwen3.5-0.8B-OT-eng-reg.py    <- Stage 2 main for Qwen3.5-0.8B (DDP)
├── optimal_transport_evaluation/     <- evaluate Stage 1 base + Stage 2 LoRA adapter
│   ├── MMMLU_evaluation.py
│   ├── XNLI_evaluation.py
│   └── XSQuAD_evaluation.py
├── zero-shot/                        <- vanilla Llama-3-8B-Instruct baselines
│   ├── MMMLU_evaluation.py
│   ├── XNLI_evaluation.py
│   └── XSQuAD_evaluation.py
├── download_data.py
├── requirements.txt
└── README.md
```

## Setup

1. Clone the repository and add a Hugging Face token to `.env`.

```bash
git clone https://github.com/TracDucAnh/Multilingual-Optimal-Transport.git
cd Multilingual-Optimal-Transport

echo 'HF_TOKEN = "YOUR HF TOKEN"' > .env
```

2. Install the requirements.

```bash
pip install -r requirements.txt
```

The Qwen3.5 scripts also need:

- A `transformers` version that supports Qwen3.5 (`model_type: qwen3_5`). The scripts were tested with 5.27.0.
- Optionally, the fast Gated DeltaNet kernels. Without them the reference PyTorch implementation runs instead, which gives the same results but more slowly:

```bash
pip install flash-linear-attention causal-conv1d
```

3. Download all datasets.

```bash
python download_data.py --root raw_data/
```

This creates:

```bash
raw_data/
├── english/      <- SQuAD, SNLI, MMLU            (Stage 1)
├── alignment/    <- FLORES-200, OPUS-100         (Stage 2)
└── downstream/   <- XQuAD, XNLI, MMMLU           (evaluation)
```

Every script pushes checkpoints and its training state to the Hugging Face Hub and resumes automatically from the last pushed state. A `--hub_repo` value without a `/` gets the prefix `ducanhdinh/`, so pass `your-username/repo-name` to use your own account.

## Llama-3-8B-Instruct

### Stage 1: English task fine-tuning

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python finetune/Llama3-8B-Finetuning.py \
    --data_root raw_data/english/ \
    --output_dir ./checkpoints \
    --hub_repo Llama3-8B-Finetune \
    --epochs 3 \
    --batch_size 16 \
    --lr 2e-5 \
    --freeze_layers 8 \
    --save_iter 500
```

### Stage 2: OT + English regularisation (main method)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node=4 optimal_transport/Llama3-8B-OT-eng-reg.py \
    --gpus 4 \
    --base_model ducanhdinh/Llama3-8B-Finetune \
    --data_root raw_data/alignment/ \
    --output_dir ./ot_eng_reg_checkpoints \
    --hub_repo Llama3-8B-OT-EngReg \
    --epochs 3 \
    --batch_size 128 \
    --grad_accum 4 \
    --lr 2e-5 \
    --lambda_ot 10 \
    --lambda_reg 50 \
    --sinkhorn_eps 0.1 \
    --sinkhorn_iters 100 \
    --opus_ratio 0.1 \
    --mean_layer false \
    --max_length 256 \
    --save_iter 200
```

`--batch_size` is the **global** batch size. Each GPU gets `batch_size / gpus` samples, and `--gpus` must equal `--nproc_per_node`.

### Ablation: L_OT only

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node=2 optimal_transport/Llama3-8B-OT_no_L_LM.py \
    --gpus 2 \
    --base_model ducanhdinh/Llama3-8B-Finetune \
    --data_root raw_data/alignment/ \
    --output_dir ./ot_checkpoints_dist \
    --hub_repo Llama3-8B-OT \
    --epochs 3 \
    --batch_size 32 \
    --grad_accum 4 \
    --lr 1e-4 \
    --sinkhorn_eps 0.1 \
    --sinkhorn_iters 50 \
    --opus_ratio 0.02 \
    --eng_eng_ratio 0.3 \
    --mean_layer true \
    --max_length 256 \
    --save_iter 200 \
    --num_workers 4 \
    --bf16 \
    --gradient_checkpointing
```

The layer-range ablations (Early / Middle / Deep) use the `--middle_layers` flag, for example `--middle_layers 0:8`, `8:24` or `24:32`. The Sinkhorn ablations change `--sinkhorn_eps` and `--sinkhorn_iters`.

### Evaluation

Each evaluation script loads the Stage 1 model from `--base_model`, attaches the Stage 2 LoRA adapter from `--hub_repo`, merges them and runs generation.

```bash
python optimal_transport_evaluation/XNLI_evaluation.py   --data_root raw_data/ --base_model ducanhdinh/Llama3-8B-Finetune --hub_repo ducanhdinh/Llama3-8B-OT-EngReg
python optimal_transport_evaluation/MMMLU_evaluation.py  --data_root raw_data/ --base_model ducanhdinh/Llama3-8B-Finetune --hub_repo ducanhdinh/Llama3-8B-OT-EngReg
python optimal_transport_evaluation/XSQuAD_evaluation.py --data_root raw_data/ --base_model ducanhdinh/Llama3-8B-Finetune --hub_repo ducanhdinh/Llama3-8B-OT-EngReg
```

The vanilla Llama-3-8B-Instruct baselines need no adapter:

```bash
python zero-shot/XNLI_evaluation.py   --data_root raw_data/
python zero-shot/MMMLU_evaluation.py  --data_root raw_data/
python zero-shot/XSQuAD_evaluation.py --data_root raw_data/
```

## Qwen3.5-0.8B

This backbone uses the same two-stage pipeline and the same hyperparameters as Llama. The base checkpoint is [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B), the instruction-tuned model, run in non-thinking mode.

### Stage 1: English task fine-tuning (top N=4 layers)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python finetune/Qwen3.5-0.8B-Finetuning.py \
    --model_name Qwen/Qwen3.5-0.8B \
    --data_root raw_data/english/ \
    --output_dir ./checkpoints_qwen \
    --hub_repo Qwen3.5-0.8B-Finetune \
    --epochs 3 \
    --batch_size 16 \
    --lr 2e-5 \
    --freeze_layers 4 \
    --save_iter 500
```

### Stage 2: OT + English regularisation

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node=4 optimal_transport/Qwen3.5-0.8B-OT-eng-reg.py \
    --gpus 4 \
    --base_model ducanhdinh/Qwen3.5-0.8B-Finetune \
    --data_root raw_data/alignment/ \
    --output_dir ./ot_eng_reg_checkpoints_qwen \
    --hub_repo Qwen3.5-0.8B-OT-EngReg \
    --epochs 3 \
    --batch_size 128 \
    --grad_accum 4 \
    --lr 2e-5 \
    --lambda_ot 10 \
    --lambda_reg 50 \
    --sinkhorn_eps 0.1 \
    --sinkhorn_iters 100 \
    --opus_ratio 0.1 \
    --mean_layer false \
    --max_length 256 \
    --save_iter 200
```

These values are also the script's defaults.

### Evaluation

The evaluation scripts are the same ones used for Llama. Pass the Qwen repositories:

```bash
python optimal_transport_evaluation/XNLI_evaluation.py   --data_root raw_data/ --base_model ducanhdinh/Qwen3.5-0.8B-Finetune --hub_repo ducanhdinh/Qwen3.5-0.8B-OT-EngReg
python optimal_transport_evaluation/MMMLU_evaluation.py  --data_root raw_data/ --base_model ducanhdinh/Qwen3.5-0.8B-Finetune --hub_repo ducanhdinh/Qwen3.5-0.8B-OT-EngReg
python optimal_transport_evaluation/XSQuAD_evaluation.py --data_root raw_data/ --base_model ducanhdinh/Qwen3.5-0.8B-Finetune --hub_repo ducanhdinh/Qwen3.5-0.8B-OT-EngReg
```

### How the Qwen3.5 scripts differ from the Llama scripts

- **Layer selection.** The scripts read `config.layer_types` and align only `full_attention` layers. The Gated DeltaNet layers hold a compressed recurrent state rather than token-level attention, so they are skipped.
  - `--middle_layers auto` or a range `a:b` keeps the full-attention layers inside that range. For example, `0:6` gives `[3]` and `18:24` gives `[19, 23]`.
  - An explicit list such as `7,11,15` must contain only full-attention layers. Otherwise the script exits with an error.
- **Attention outputs.** `out.attentions` contains only the 6 full-attention layers, not one entry per layer. Each aligned layer index is mapped to its position in that list before attention-weighted pooling.
- **Model class.** `Qwen/Qwen3.5-0.8B` is a vision-language checkpoint (`Qwen3_5ForConditionalGeneration`). `AutoModelForCausalLM` loads its text-only `Qwen3_5ForCausalLM` part. The Stage 1 checkpoint is saved as text-only (`qwen3_5_text`).
- **Tied `lm_head`.** In Qwen3.5-0.8B, `lm_head` shares its weights with `embed_tokens`. Training it would change the input embeddings, and with them the middle-layer anchor used in Stage 2. Stage 1 therefore trains only the top N layers plus the final norm. Add `--train_tied_lm_head` to train the tied `lm_head` as well.
- **Chat template.** The Qwen3.5-0.8B chat template defaults to non-thinking mode (`<think>\n\n</think>\n\n`), so the existing dataloaders work without changes.
