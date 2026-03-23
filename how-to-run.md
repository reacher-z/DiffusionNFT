# How to Run: QwenImageEdit NFT RL Training

## Requirements

- **GPU**: 4x NVIDIA L40S (46 GB each). All 4 GPUs are used via DDP.
- **Python**: 3.11+
- **CUDA**: 12.4
- **OS**: Linux

## 1. Clone the Repo

```bash
git clone git@github.com:reacher-z/DiffusionNFT.git
cd DiffusionNFT
```

## 2. Set Up Environment

```bash
python -m venv .venv
source .venv/bin/activate

# PyTorch (CUDA 12.4)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# diffusers from source (must be this commit for QwenImageEditPipeline support)
pip install git+https://github.com/huggingface/diffusers@11a3284cee024bfff017408b303d18e88981d2ea

# Other dependencies
pip install -e .

# Key package versions for reference:
#   torch==2.6.0+cu124
#   diffusers==0.38.0.dev0 (from git commit 11a3284c)
#   transformers==5.3.0
#   peft==0.18.1
#   accelerate==1.13.0
#   wandb==0.25.1
#   einops==0.8.2
#   ml_collections
#   absl-py
#   sentencepiece
```

## 3. Dataset

The dataset is already included at `dataset/image_edit/`:

```
dataset/image_edit/
  train.jsonl    # 8 items
  test.jsonl     # 2 items
  images/
    test_001.jpg
    test_002.jpg
```

JSONL format:
```json
{"image_path": "images/test_001.jpg", "prompt": "Change the background color to green", "metadata": {}}
```

## 4. Model Download

The model `Qwen/Qwen-Image-Edit` will be auto-downloaded from HuggingFace on first run. Make sure you have:

```bash
# Login to HuggingFace (if model is gated)
huggingface-cli login

# Or set token
export HF_TOKEN=your_token
```

The model is ~41 GB (transformer) + ~16.6 GB (text encoder) + ~0.5 GB (VAE).

## 5. Run Training

```bash
source .venv/bin/activate

WANDB_MODE=offline \
PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup torchrun --nproc_per_node=4 \
  scripts/train_nft_qwenimage_edit.py \
  --config config/nft_qwenimage_edit.py:qwenimage_edit_pickscore \
  > /tmp/train_nft_output.log 2>&1 &

echo "PID: $!"
```

### Key flags explained

| Flag | Purpose |
|------|---------|
| `WANDB_MODE=offline` | Don't sync to wandb cloud (use `online` if you want cloud logging) |
| `PYTHONUNBUFFERED=1` | Real-time log output |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Prevents CUDA memory fragmentation OOM |
| `--nproc_per_node=4` | Use all 4 GPUs |
| `qwenimage_edit_pickscore` | Config variant using PickScore as reward |

### Other config variants

```bash
# PickScore reward (default)
--config config/nft_qwenimage_edit.py:qwenimage_edit_pickscore

# Aesthetic reward
--config config/nft_qwenimage_edit.py:qwenimage_edit_aesthetic

# Multi-reward (PickScore + Aesthetic)
--config config/nft_qwenimage_edit.py:qwenimage_edit_multi_reward
```

## 6. Monitor Training

```bash
# Check progress
grep -E "Epoch.*sampling|Epoch.*training" /tmp/train_nft_output.log | tail -5

# Check GPU utilization
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader

# Check for errors
grep -E "Error|OOM|Traceback" /tmp/train_nft_output.log

# Tail live output
tail -f /tmp/train_nft_output.log
```

## 7. Expected Behavior

### Startup sequence (~40s total)

1. **Pipeline load** (~3s): Loads QwenImageEditPipeline from HF cache
2. **Pre-compute embeddings** (~16s): Moves text encoder to GPU, encodes all 10 dataset items, moves text encoder back to CPU. You should see:
   ```
   Pre-computing text encoder embeddings on GPU...
   Pre-computed 10 prompt embeddings and 2 image latents in 15.8s
   ```
3. **Transformer load** (~20s): Loads 41 GB transformer + LoRA to GPU
4. **Training starts**: `***** Running training *****`

### Per-epoch timing (~6 min)

- **Sampling phase**: 8 batches x ~7s = ~51s
- **Reward computation**: ~5s (PickScore on CPU)
- **Training phase**: 8 batches x 19 timesteps x ~2s = ~5 min

### GPU memory

- During pre-compute: ~17 GB/GPU (text encoder + VAE)
- During training: ~43-45 GB/GPU (transformer + LoRA + optimizer + VAE)

## 8. Resume from Checkpoint

Checkpoints are saved every 30 epochs to `logs/nft/qwenimage_edit/pickscore/checkpoints/`.

```bash
WANDB_MODE=offline \
PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup torchrun --nproc_per_node=4 \
  scripts/train_nft_qwenimage_edit.py \
  --config config/nft_qwenimage_edit.py:qwenimage_edit_pickscore \
  --config.resume_from logs/nft/qwenimage_edit/pickscore/checkpoints/checkpoint-60 \
  > /tmp/train_nft_output.log 2>&1 &
```

## 9. Troubleshooting

### CUDA OOM during transformer load
Make sure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set. Also check no zombie GPU processes exist:
```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
# Kill if needed:
kill -9 <pid>
```

### Training killed but GPU memory not freed
```bash
# Force kill all GPU processes
nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9
```

### NCCL errors
```bash
# Set NCCL debug logging
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=eth0  # or your network interface
```

### Model not found
Make sure `Qwen/Qwen-Image-Edit` is accessible. If behind a firewall:
```bash
# Pre-download model
python -c "from diffusers import QwenImageEditPipeline; QwenImageEditPipeline.from_pretrained('Qwen/Qwen-Image-Edit', torch_dtype='auto')"
```
