"""Reference outputs for the Yumon decoder port (examples/yumon), from the PyTorch model.

    <yumon-pet>/python-train/.venv/Scripts/python -I scripts/yumon_reference.py \
        --python-train ../yumon-pet/python-train --checkpoint public/models/yumon-pytorch-cp1

Writes <checkpoint>/reference.json: tokenizer cases, full fp32 CPU logits and per-stage hidden
states for two prompts, and greedy (argmax) continuations. Hyperfield must reproduce them.
"""
import argparse
import json
import os
import sys

TEXTS = [
    "Human: How do plants grow?\nYumon: ",
    "Tell me about friendship.",
    "  Hello,   World!! It's 3:45pm - don't {panic} [ok]\n\n\"quoted\" CAFÉ naïve 日本語 emoji 🙂 tabs\there",
    "fn main() { println!(\"hi\"); }",
    "<BOS>raw special<EOS>",
]
LOGIT_CASES = [
    ("How do plants grow?", "plants grow by taking in water and light."),
    ("Tell me about friendship.", "friends help each other."),
]
GREEDY_PROMPTS = ["How do plants grow?", "What is the universe?", "Tell me about friendship."]
GREEDY_TOKENS = 40


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--python-train", required=True, help="yumon-pet/python-train (dec_model.py, dec_data.py)")
    p.add_argument("--checkpoint", required=True, help="dir with model.pt, config.json, tokenizer.json")
    args = p.parse_args()
    sys.path.insert(0, os.path.abspath(args.python_train))
    import torch
    from tokenizers import Tokenizer
    from dec_data import BOS, EOS, LANGUAGE_SEPARATOR, PAD
    from dec_model import DecConfig, YumonDec

    d = args.checkpoint
    with open(os.path.join(d, "config.json")) as f:
        cfg = DecConfig.from_dict(json.load(f)["model"])
    model = YumonDec(cfg).eval()
    model.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cpu"))
    tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    sep = tok.encode(LANGUAGE_SEPARATOR, add_special_tokens=False).ids

    def prompt_ids(prompt):
        return [BOS] + tok.encode("Human: " + prompt, add_special_tokens=False).ids + sep

    tokenizer_cases = []
    for text in TEXTS:
        ids = tok.encode(text, add_special_tokens=False).ids
        tokenizer_cases.append({"text": text, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)})

    # Hidden states after each stage, captured with forward hooks.
    stages = {}
    hooks = [model.embed_in.register_forward_hook(lambda m, i, o: stages.__setitem__("embed_in", o))]
    for l in cfg.ngram.layers if cfg.ngram else []:
        hooks.append(model.ngram[str(l)].register_forward_hook(lambda m, i, o, l=l: stages.__setitem__(f"ngram.{l}", o[0])))
    for l, b in enumerate(model.blocks):
        hooks.append(b.register_forward_hook(lambda m, i, o, l=l: stages.__setitem__(f"blocks.{l}", o)))
    hooks.append(model.norm.register_forward_hook(lambda m, i, o: stages.__setitem__("norm", o)))

    rnd = lambda rows: [[round(v, 5) for v in row] for row in rows]
    logit_cases = []
    with torch.no_grad():
        for prompt, reply in LOGIT_CASES:
            ids = (prompt_ids(prompt) + tok.encode(reply, add_special_tokens=False).ids)[: cfg.max_seq_len]
            stages.clear()
            logits, _ = model(torch.tensor([ids]))
            logit_cases.append({
                "tokens": ids,
                "logits": rnd(logits[0].tolist()),
                "stages": {k: rnd(v[0].tolist()) for k, v in stages.items()},
            })
        for h in hooks:
            h.remove()

        greedy = []
        for prompt in GREEDY_PROMPTS:
            ids = prompt_ids(prompt)
            out = []
            for _ in range(GREEDY_TOKENS):
                logits, _ = model(torch.tensor([ids]))
                nxt = int(logits[0, -1].argmax())
                if nxt in (PAD, EOS):
                    break
                ids.append(nxt)
                out.append(nxt)
            text = tok.decode([t for t in out if t not in (PAD, BOS, EOS)], skip_special_tokens=False)
            greedy.append({"prompt": prompt, "promptIds": prompt_ids(prompt), "ids": out, "text": text})

    ref = {
        "torch": torch.__version__,
        "params": model.param_count(),
        "separator": LANGUAGE_SEPARATOR,
        "tokenizer": tokenizer_cases,
        "logits": logit_cases,
        "greedy": greedy,
    }
    with open(os.path.join(d, "reference.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False)
    for g in greedy:
        print(ascii(f"{g['prompt']} -> {g['text']}"))
    print(f"wrote {os.path.join(d, 'reference.json')} ({model.param_count():,} params, torch {torch.__version__})")


if __name__ == "__main__":
    main()
