import argparse
import json
import os
from typing import List

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, normalizers
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def build_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Replace("\r\n", "\n"),
        normalizers.Replace("\r", "\n"),
    ])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def train_bpe(input_files: List[str], output_json: str, vocab_size: int, min_frequency: int) -> None:
    missing = [p for p in input_files if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing input files: {missing}")

    tokenizer = build_tokenizer()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train(input_files, trainer)

    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    tokenizer.post_processor = TemplateProcessing(
        single="$A",
        pair="$A $B",
        special_tokens=[("<bos>", bos_id), ("<eos>", eos_id)],
    )

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    tokenizer.save(output_json)

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": tokenizer.token_to_id("<pad>"),
        "unk_id": tokenizer.token_to_id("<unk>"),
    }
    meta_path = os.path.splitext(output_json)[0] + ".meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved tokenizer to: {output_json}")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_files", nargs="+", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--vocab_size", type=int, default=32768)
    parser.add_argument("--min_frequency", type=int, default=2)
    args = parser.parse_args()

    train_bpe(
        input_files=args.input_files,
        output_json=args.output_json,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
