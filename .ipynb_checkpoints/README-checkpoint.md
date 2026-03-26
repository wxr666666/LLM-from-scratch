# LLM Pretrain Project - Phase B Minimal Closed Loop

这一版代码专门对应你的 **Phase B**：

- 训练 smoke tokenizer
- 把 raw txt tokenize 成 `.bin`
- 用现代 decoder-only Transformer（PreNorm + RMSNorm + RoPE + SwiGLU + GQA）跑通 smoke train
- 支持 bf16、gradient checkpointing、checkpoint save/resume、val loss

## 目录

```text
llm_pretrain_project_phase_b/
├── configs/
├── scripts/
├── src/
├── data/
├── checkpoints/
└── logs/
```

## 1. 安装依赖

```bash
cd /root/autodl-tmp/llm_pretrain_project
pip install -r requirements.txt
```

## 2. 下载 debug 数据

```bash
bash scripts/01_download_debug_data.sh
```

## 3. 训练 smoke tokenizer

```bash
bash scripts/02_train_smoke_tokenizer.sh
```

## 4. tokenize train / valid

```bash
bash scripts/03_tokenize_data.sh
```

## 5. 跑 smoke 训练

```bash
bash scripts/04_train_smoke.sh
```

## 6. resume

```bash
python -m src.train.train --config configs/smoke.yaml --resume checkpoints/smoke/last.pt
```

## 说明

1. Attention 主线直接走 `torch.nn.functional.scaled_dot_product_attention`。
   在新版本 PyTorch + CUDA 上，它会自动尽量使用 flash / efficient backend。
2. 这版已经支持 GQA，但实现方式是把 K/V 按组展开到 query heads，简单稳妥，适合先跑通。
3. `tokenize_corpus.py` 默认按“行”编码，并在每一行末尾加 `<eos>`。对于 debug 数据完全够用。
4. 这一版重点是先通，不是最终极限吞吐实现。
