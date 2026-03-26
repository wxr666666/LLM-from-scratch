import argparse
import json
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

from src.model.transformer import TransformerConfig, TransformerLM


def load_model(ckpt_path: str, config_path: str, device: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = TransformerConfig(**cfg["model"])
    model = TransformerLM(model_cfg)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    return model, cfg


def load_tokenizer(tokenizer_json: str):
    tokenizer = Tokenizer.from_file(tokenizer_json)

    meta_path = str(Path(tokenizer_json).with_suffix(".meta.json"))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return tokenizer, meta


@torch.no_grad()
def generate(
    model,
    tokenizer,
    meta,
    prompt: str,
    device: str,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
):
    enc = tokenizer.encode(prompt)
    input_ids = enc.ids

    eos_id = meta["eos_id"]
    max_seq_len = model.config.max_seq_len

    x = torch.tensor([input_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        if x.size(1) > max_seq_len:
            x_cond = x[:, -max_seq_len:]
        else:
            x_cond = x

        logits, _ = model(x_cond)
        logits = logits[:, -1, :]  # 只取最后一个位置的输出

        if temperature <= 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature

            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        x = torch.cat([x, next_token], dim=1)

        if next_token.item() == eos_id:
            break

    output_ids = x[0].tolist()
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return text


def interactive_chat(args):
    device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    model, cfg = load_model(args.ckpt, args.config, device)
    tokenizer, meta = load_tokenizer(cfg["paths"]["tokenizer_json"])

    print(f"Loaded checkpoint: {args.ckpt}")
    print(f"Device: {device}")
    print("Type 'exit' to quit.\n")

    history = ""

    while True:
        user_text = input("User: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break

        if args.chat_format:
            history += f"User: {user_text}\nAssistant:"
            prompt = history
        else:
            prompt = user_text

        out = generate(
            model=model,
            tokenizer=tokenizer,
            meta=meta,
            prompt=prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )

        if args.chat_format:
            reply = out[len(prompt):].strip()
            print(f"Assistant: {reply}\n")
            history += reply + "\n"
        else:
            print(out)
            print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/smoke/best.pt")
    parser.add_argument("--config", type=str, default="configs/smoke.yaml")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--chat_format", action="store_true")
    args = parser.parse_args()

    interactive_chat(args)


if __name__ == "__main__":
    main()