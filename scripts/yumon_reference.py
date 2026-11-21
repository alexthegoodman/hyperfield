"""Reference outputs for the Yumon decoder port (examples/yumon), from the PyTorch model.

    <yumon-pet>/python-train/.venv/Scripts/python -I scripts/yumon_reference.py \
        --python-train ../yumon-pet/python-train --checkpoint public/models/yumon-pytorch-cp1 \
        [--eval-cache ../yumon-pet/training-cache/massive-2/pretrain/samples.bin]

Writes <checkpoint>/reference.json: tokenizer cases, full fp32 CPU logits and per-stage hidden
states for two prompts, and greedy (argmax) continuations. Hyperfield must reproduce them.

For each model-int8.safetensors / model-int4.safetensors present (npm run quantize:yumon), the
weights are dequantized here and run through the same PyTorch model: reference-int8.json and
reference-int4.json hold the logits and greedy replies Hyperfield's quantized kernels must match.

With --eval-cache (train_dec.py's sample cache), eval.json gets held-out samples (the
validation split train_dec.py draws) and each variant's loss on them.
"""
import argparse
import json
import math
import os
import struct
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
VARIANTS = ["int8", "int4"]


def read_safetensors(path, torch):
    """Tensors and metadata of a safetensors file (F32/F16/I8/U8 only)."""
    with open(path, "rb") as f:
        raw = f.read()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    meta = header.pop("__metadata__", {})
    data = memoryview(raw)[8 + n:]
    dtypes = {"F32": torch.float32, "F16": torch.float16, "I8": torch.int8, "U8": torch.uint8}
    tensors = {}
    for name, h in header.items():
        a, b = h["data_offsets"]
        tensors[name] = torch.frombuffer(bytearray(data[a:b]), dtype=dtypes[h["dtype"]]).reshape(h["shape"])
    return tensors, meta


def dequantized_state(path, torch):
    """The f32 state dict a Hyperfield quantized file stands for: ints * f16 scale per group."""
    tensors, meta = read_safetensors(path, torch)
    quant = json.loads(meta.get("hyperfield.quant", "{}"))
    out = {}
    for name, t in tensors.items():
        if name.endswith(".scales") and name[:-len(".scales")] in quant:
            continue
        if name not in quant:
            out[name] = t.float()
            continue
        bits, group = quant[name]["bits"], quant[name]["groupSize"]
        if bits == 8:
            ints = t.to(torch.int32)
        else:  # two nibbles per byte, low first, two's complement
            ints = torch.stack([t & 0xF, t >> 4], -1).reshape(t.shape[0], -1).to(torch.int32)
            ints = torch.where(ints >= 8, ints - 16, ints)
        scales = tensors[name + ".scales"].float()
        out[name] = (ints.float().reshape(ints.shape[0], -1, group) * scales.unsqueeze(-1)).reshape(ints.shape)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--python-train", required=True, help="yumon-pet/python-train (dec_model.py, dec_data.py)")
    p.add_argument("--checkpoint", required=True, help="dir with model.pt, config.json, tokenizer.json")
    p.add_argument("--eval-cache", help="train_dec.py sample cache (samples.bin) for eval.json")
    p.add_argument("--eval-samples", type=int, help="default: every held-out sample")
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

    def run(m, with_stages):
        logit_cases = []
        with torch.no_grad():
            for prompt, reply in LOGIT_CASES:
                ids = (prompt_ids(prompt) + tok.encode(reply, add_special_tokens=False).ids)[: cfg.max_seq_len]
                stages.clear()
                logits, _ = m(torch.tensor([ids]))
                case = {"tokens": ids, "logits": rnd(logits[0].tolist())}
                if with_stages:
                    case["stages"] = {k: rnd(v[0].tolist()) for k, v in stages.items()}
                logit_cases.append(case)
            greedy = []
            for prompt in GREEDY_PROMPTS:
                ids = prompt_ids(prompt)
                out = []
                for _ in range(GREEDY_TOKENS):
                    logits, _ = m(torch.tensor([ids]))
                    nxt = int(logits[0, -1].argmax())
                    if nxt in (PAD, EOS):
                        break
                    ids.append(nxt)
                    out.append(nxt)
                text = tok.decode([t for t in out if t not in (PAD, BOS, EOS)], skip_special_tokens=False)
                greedy.append({"prompt": prompt, "promptIds": prompt_ids(prompt), "ids": out, "text": text})
        return logit_cases, greedy

    logit_cases, greedy = run(model, True)
    for h in hooks:
        h.remove()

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

    models = {"f32": model}
    for v in VARIANTS:
        path = os.path.join(d, f"model-{v}.safetensors")
        if not os.path.exists(path):
            print(f"skipping {v}: no {path}")
            continue
        qm = YumonDec(cfg).eval()
        qm.load_state_dict(dequantized_state(path, torch))
        models[v] = qm
        cases, g = run(qm, False)
        with open(os.path.join(d, f"reference-{v}.json"), "w", encoding="utf-8") as f:
            json.dump({"torch": torch.__version__, "variant": v, "logits": cases, "greedy": g}, f, ensure_ascii=False)
        err = max(abs(a - b) for c, q in zip(logit_cases, cases) for ra, rb in zip(c["logits"], q["logits"]) for a, b in zip(ra, rb))
        for x in g:
            print(ascii(f"  [{v}] {x['prompt']} -> {x['text']}"))
        print(f"wrote reference-{v}.json (max |logit - f32 logit| {err:.3f})")

    if args.eval_cache:
        write_eval(args, cfg, models, torch, tok, sep, d)


def write_eval(args, cfg, models, torch, tok, sep, d):
    import torch.nn.functional as F
    from dec_data import PAD, build_batch, load_cache, split

    with open(os.path.join(d, "config.json")) as f:
        code_cfg = json.load(f)["code_config"]
    cache = load_cache(args.eval_cache, cfg.max_seq_len)
    if cache.meta.get("seed") != code_cfg["seed"]:
        raise SystemExit("cache seed differs from the checkpoint's config seed - not the training cache?")
    _, val_idx = split(cache, code_cfg["validation_fraction"], code_cfg["seed"])
    samples = []
    for i in val_idx[: args.eval_samples or None]:
        seq, tgt, _ = build_batch(cache, [int(i)], sep, cfg.max_seq_len)
        samples.append({"tokens": seq[0].tolist(), "targets": tgt[0].tolist()})
    results = {}
    ref_logp = []
    with torch.no_grad():
        for name, m in models.items():
            nll, count, top1, kl, agree = 0.0, 0, 0, 0.0, 0
            for k, s in enumerate(samples):
                logits, _ = m(torch.tensor([s["tokens"]]))
                tgt = torch.tensor(s["targets"])
                mask = tgt != PAD
                logp = F.log_softmax(logits[0].double(), -1)[mask]
                nll += float(-logp.gather(1, tgt[mask].unsqueeze(1)).sum())
                count += int(mask.sum())
                top1 += int((logp.argmax(-1) == tgt[mask]).sum())
                if name == "f32":
                    ref_logp.append(logp)
                else:
                    p = ref_logp[k]
                    kl += float((p.exp() * (p - logp)).sum())
                    agree += int((p.argmax(-1) == logp.argmax(-1)).sum())
            r = {"nll": nll, "tokens": count, "loss": nll / count, "ppl": math.exp(nll / count), "top1": top1 / count}
            if name != "f32":
                r["klFromF32"] = kl / count
                r["argmaxAgreesWithF32"] = agree / count
            results[name] = r
            extra = f", KL {r['klFromF32']:.4f}, argmax agrees {r['argmaxAgreesWithF32']:.3f}" if name != "f32" else ""
            print(f"eval {name}: loss {r['loss']:.4f}, ppl {r['ppl']:.2f}, top-1 {r['top1']:.3f}{extra}")
    out = {"heldOut": len(val_idx), "samples": samples, "results": results}
    with open(os.path.join(d, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"wrote eval.json ({len(samples)} of {len(val_idx)} held-out samples, {results['f32']['tokens']} supervised tokens)")


if __name__ == "__main__":
    main()
