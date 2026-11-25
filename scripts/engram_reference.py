"""Reference data for Hyperfield's nn.Engram, from DeepSeek's Engram demo code.

The classes between the markers are transcribed from deepseek-ai/Engram `engram_demo_v1.py`
(https://github.com/deepseek-ai/Engram), with the same math line for line. Changes: configs are
constructor arguments instead of module globals, and the DeepSeek-V3 CompressedTokenizer is
left out of the layer (the layer test hashes raw ids, i.e. an identity compression).

Default mode builds two Engram layers with random weights and writes their state dicts, numpy
multipliers, primes, hash ids, a forward output and the gradients of a fixed loss to JSON:

  python -I scripts/engram_reference.py --out tests/fixtures/engram-reference.json [--hc 2]

With --tokenizer, it compresses a Hugging Face tokenizer.json the way the demo's
CompressedTokenizer does (decoding with `tokenizers` instead of `transformers`) and writes the
lookup table:

  python -I scripts/engram_reference.py --tokenizer tokenizer.json --out lookup.json
"""

import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn
from sympy import isprime
from tokenizers import Regex, Tokenizer, normalizers


# ---- transcribed from engram_demo_v1.py ------------------------------------------------

class ShortConv(nn.Module):
    def __init__(self, hidden_size, kernel_size=4, dilation=1, norm_eps=1e-5, hc_mult=4, activation=True):
        super().__init__()
        self.hc_mult = hc_mult
        self.activation = activation
        total_channels = hidden_size * hc_mult
        self.conv = nn.Conv1d(in_channels=total_channels, out_channels=total_channels, kernel_size=kernel_size,
                              groups=total_channels, bias=False, padding=(kernel_size - 1) * dilation, dilation=dilation)
        self.norms = nn.ModuleList([nn.RMSNorm(hidden_size, eps=norm_eps) for _ in range(hc_mult)])
        if self.activation:
            self.act_fn = nn.SiLU()

    def forward(self, x):
        B, T, G, C = x.shape
        assert G == self.hc_mult
        normed_chunks = []
        for i in range(G):
            normed_chunks.append(self.norms[i](x[:, :, i, :]))
        x_norm = torch.cat(normed_chunks, dim=-1)
        y_bct = self.conv(x_norm.transpose(1, 2))[..., :T]
        if self.activation:
            y_bct = self.act_fn(y_bct)
        return y_bct.transpose(1, 2).view(B, T, G, C).contiguous()


def find_next_prime(start, seen_primes):
    candidate = start + 1
    while True:
        if isprime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1


class NgramHashMapping:
    def __init__(self, engram_vocab_size, max_ngram_size, n_head_per_ngram, layer_ids, tokenizer_vocab_size, pad_id, seed):
        self.vocab_size_per_ngram = engram_vocab_size
        self.max_ngram_size = max_ngram_size
        self.n_head_per_ngram = n_head_per_ngram
        self.pad_id = pad_id
        self.layer_ids = layer_ids
        self.tokenizer_vocab_size = tokenizer_vocab_size
        max_long = np.iinfo(np.int64).max
        M_max = int(max_long // self.tokenizer_vocab_size)
        half_bound = max(1, M_max // 2)
        PRIME_1 = 10007
        self.layer_multipliers = {}
        for layer_id in self.layer_ids:
            base_seed = int(seed + PRIME_1 * int(layer_id))
            g = np.random.default_rng(base_seed)
            r = g.integers(low=0, high=half_bound, size=(self.max_ngram_size,), dtype=np.int64)
            self.layer_multipliers[layer_id] = r * 2 + 1
        self.vocab_size_across_layers = self.calculate_vocab_size_across_layers()

    def calculate_vocab_size_across_layers(self):
        seen_primes = set()
        vocab_size_across_layers = {}
        for layer_id in self.layer_ids:
            all_ngram_vocab_sizes = []
            for ngram in range(2, self.max_ngram_size + 1):
                current_ngram_heads_sizes = []
                vocab_size = self.vocab_size_per_ngram[ngram - 2]
                current_prime_search_start = vocab_size - 1
                for _ in range(self.n_head_per_ngram):
                    found_prime = find_next_prime(current_prime_search_start, seen_primes)
                    seen_primes.add(found_prime)
                    current_ngram_heads_sizes.append(found_prime)
                    current_prime_search_start = found_prime
                all_ngram_vocab_sizes.append(current_ngram_heads_sizes)
            vocab_size_across_layers[layer_id] = all_ngram_vocab_sizes
        return vocab_size_across_layers

    def _get_ngram_hashes(self, input_ids, layer_id):
        x = np.asarray(input_ids, dtype=np.int64)
        B, T = x.shape
        multipliers = self.layer_multipliers[layer_id]

        def shift_k(k):
            if k == 0:
                return x
            return np.pad(x, ((0, 0), (k, 0)), mode="constant", constant_values=self.pad_id)[:, :T]

        base_shifts = [shift_k(k) for k in range(self.max_ngram_size)]
        all_hashes = []
        for n in range(2, self.max_ngram_size + 1):
            tokens = base_shifts[:n]
            mix = tokens[0] * multipliers[0]
            for k in range(1, n):
                mix = np.bitwise_xor(mix, tokens[k] * multipliers[k])
            head_vocab_sizes = self.vocab_size_across_layers[layer_id][n - 2]
            for j in range(self.n_head_per_ngram):
                all_hashes.append((mix % int(head_vocab_sizes[j])).astype(np.int64, copy=False))
        return np.stack(all_hashes, axis=2)


class MultiHeadEmbedding(nn.Module):
    def __init__(self, list_of_N, D):
        super().__init__()
        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.embedding = nn.Embedding(num_embeddings=sum(list_of_N), embedding_dim=D)

    def forward(self, input_ids):
        return self.embedding(input_ids + self.offsets)


class Engram(nn.Module):
    def __init__(self, layer_id, cfg, hidden_size, hc_mult, vocab_size):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size, self.hc_mult = hidden_size, hc_mult
        self.hash_mapping = NgramHashMapping(cfg["engram_vocab_size"], cfg["max_ngram_size"], cfg["n_head_per_ngram"],
                                             cfg["layer_ids"], vocab_size, cfg["pad_id"], cfg["seed"])
        self.multi_head_embedding = MultiHeadEmbedding(
            list_of_N=[x for y in self.hash_mapping.vocab_size_across_layers[self.layer_id] for x in y],
            D=cfg["n_embed_per_ngram"] // cfg["n_head_per_ngram"])
        self.short_conv = ShortConv(hidden_size=hidden_size, kernel_size=cfg["kernel_size"],
                                    dilation=cfg["max_ngram_size"], hc_mult=hc_mult)
        engram_hidden_size = (cfg["max_ngram_size"] - 1) * cfg["n_embed_per_ngram"]
        self.value_proj = nn.Linear(engram_hidden_size, hidden_size)
        self.key_projs = nn.ModuleList([nn.Linear(engram_hidden_size, hidden_size) for _ in range(hc_mult)])
        self.norm1 = nn.ModuleList([nn.RMSNorm(hidden_size) for _ in range(hc_mult)])
        self.norm2 = nn.ModuleList([nn.RMSNorm(hidden_size) for _ in range(hc_mult)])

    def forward(self, hidden_states, input_ids):
        hash_input_ids = torch.from_numpy(self.hash_mapping._get_ngram_hashes(input_ids, self.layer_id))
        embeddings = self.multi_head_embedding(hash_input_ids).flatten(start_dim=-2)
        gates = []
        for hc_idx in range(self.hc_mult):
            key = self.key_projs[hc_idx](embeddings)
            normed_key = self.norm1[hc_idx](key)
            normed_query = self.norm2[hc_idx](hidden_states[:, :, hc_idx, :])
            gate = (normed_key * normed_query).sum(dim=-1) / math.sqrt(self.hidden_size)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gates.append(gate.sigmoid().unsqueeze(-1))
        gates = torch.stack(gates, dim=2)
        value = gates * self.value_proj(embeddings).unsqueeze(2)
        return value + self.short_conv(value)


DEMO_NORMALIZER = normalizers.Sequence([
    normalizers.NFKC(),
    normalizers.NFD(),
    normalizers.StripAccents(),
    normalizers.Lowercase(),
    normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
    normalizers.Replace(Regex(r"^ $"), ""),
    normalizers.Strip(),
    normalizers.Replace("", " "),
])

# ---- end of the transcription ----------------------------------------------------------


def tensors(sd):
    return {k: {"shape": list(v.shape), "data": v.detach().double().flatten().tolist()} for k, v in sd.items()}


def layer_case(out_path, hc):
    V = 50
    cfg = dict(engram_vocab_size=[37, 41], max_ngram_size=3, n_embed_per_ngram=8, n_head_per_ngram=2,
               layer_ids=[1, 3], pad_id=2, seed=0, kernel_size=4)
    torch.manual_seed(0)
    B, L = 2, 12
    ids = torch.randint(0, V, (B, L))
    hidden = torch.randn(B, L, hc, 8, requires_grad=True)
    out = {"vocab": V, "batch": B, "seq": L, "cfg": cfg, "hidden_size": 8, "hc_mult": hc,
           "ids": ids.flatten().tolist(), "hidden": hidden.detach().flatten().tolist(), "layers": {},
           "torch": torch.__version__, "numpy": np.__version__}
    for layer_id in cfg["layer_ids"]:
        layer = Engram(layer_id, cfg, hidden_size=8, hc_mult=hc, vocab_size=V)
        with torch.no_grad():
            for p in layer.parameters():
                p.copy_(torch.randn_like(p) * 0.5)
        hm = layer.hash_mapping
        y = layer(hidden, ids.numpy())
        r = torch.randn_like(y)
        hidden.grad = None
        (y * r).sum().backward()
        out["layers"][layer_id] = {
            "multipliers": [str(int(m)) for m in hm.layer_multipliers[layer_id]],
            "primes": hm.vocab_size_across_layers[layer_id],
            "hash": hm._get_ngram_hashes(ids.numpy(), layer_id).flatten().tolist(),
            "state": tensors(layer.state_dict()),
            "y": y.detach().flatten().tolist(),
            "r": r.flatten().tolist(),
            "grads": {k: p.grad.flatten().tolist() for k, p in layer.named_parameters()},
            "hidden_grad": hidden.grad.flatten().tolist(),
        }
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"wrote {out_path} (torch {torch.__version__}, numpy {np.__version__})")


def tokenizer_case(tok_path, out_path):
    tok = Tokenizer.from_file(tok_path)
    key2new, lookup = {}, []
    n = tok.get_vocab_size(with_added_tokens=True)
    for tid in range(n):
        text = tok.decode([tid], skip_special_tokens=False)
        if "�" in text:
            key = tok.id_to_token(tid)
        else:
            norm = DEMO_NORMALIZER.normalize_str(text)
            key = norm if norm else text
        lookup.append(key2new.setdefault(key, len(key2new)))
    with open(out_path, "w") as f:
        json.dump({"vocab": n, "size": len(key2new), "lookup": lookup}, f)
    print(f"{n} tokens -> {len(key2new)} ({100 * (1 - len(key2new) / n):.2f}% fewer)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--hc", type=int, default=2, help="hyper-connection streams in the layer case")
    a = ap.parse_args()
    if a.tokenizer:
        tokenizer_case(a.tokenizer, a.out)
    else:
        layer_case(a.out, a.hc)
