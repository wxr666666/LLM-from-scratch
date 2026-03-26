import argparse
import json
import os
from typing import List

import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm


def batched(iterable: List[str], batch_size: int):
    for i in range(0, len(iterable), batch_size):
        yield iterable[i:i + batch_size]


def encode_file(tokenizer_json: str, input_txt: str, output_bin: str, batch_size: int = 2048) -> None:
    if not os.path.exists(input_txt):
        raise FileNotFoundError(input_txt)

    tokenizer = Tokenizer.from_file(tokenizer_json)
    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        raise ValueError("Tokenizer missing <eos> token")

    os.makedirs(os.path.dirname(output_bin), exist_ok=True)

    total_tokens = 0
    total_lines = 0

    with open(input_txt, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]

    with open(output_bin, "wb") as out_f:
        for batch_lines in tqdm(list(batched(lines, batch_size)), desc=f"Encoding {os.path.basename(input_txt)}"):
            encoded = tokenizer.encode_batch(batch_lines)
            arrays = []
            for enc in encoded:
                ids = enc.ids + [eos_id]
                arr = np.asarray(ids, dtype=np.uint16)
                arrays.append(arr)
                total_tokens += len(ids)
            if arrays:
                np.concatenate(arrays).tofile(out_f)
            total_lines += len(batch_lines)

    meta = {
        "input_txt": input_txt,
        "output_bin": output_bin,
        "dtype": "uint16",
        "total_lines": total_lines,
        "total_tokens": total_tokens,
        "eos_id": eos_id,
    }
    with open(output_bin + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer_json", required=True)
    parser.add_argument("--input_txt", required=True)
    parser.add_argument("--output_bin", required=True)
    parser.add_argument("--batch_size", type=int, default=2048)
    args = parser.parse_args()
    encode_file(args.tokenizer_json, args.input_txt, args.output_bin, args.batch_size)
