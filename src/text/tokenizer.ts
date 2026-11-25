/**
 * Hugging Face `tokenizer.json` (the `tokenizers` library format), BPE models only: added
 * tokens, NFC/NFD/NFKC/NFKD/Lowercase/Strip normalizers, ByteLevel / Whitespace pre-tokenizers,
 * ByteLevel decoder and TemplateProcessing. Unsupported components throw on load rather than
 * tokenizing differently from Python.
 */

interface AddedToken {
  id: number;
  content: string;
  special: boolean;
  normalized: boolean;
}

interface Json {
  [k: string]: any;
}

export interface EncodeOptions {
  /** Apply the post-processor template (e.g. <BOS> ... <EOS>). Default true, as in Python. */
  addSpecialTokens?: boolean;
}

export interface DecodeOptions {
  /** Default true, as in Python. */
  skipSpecialTokens?: boolean;
}

export class Tokenizer {
  private readonly vocab: Map<string, number>;
  private readonly idToToken: string[];
  private readonly ranks: Map<string, number>;
  private readonly added: AddedToken[];
  private readonly addedById = new Map<number, AddedToken>();
  private readonly normalizers: ((s: string) => string)[];
  private readonly preTokenize: (s: string) => string[];
  private readonly byteLevelDecode: boolean;
  private readonly template: { single: (string | number)[] } | null;
  private readonly unkId: number | null;
  private readonly cache = new Map<string, number[]>();

  private constructor(json: Json) {
    const model = json.model;
    if (model?.type !== "BPE") throw new Error(`Tokenizer: only BPE models are supported, got ${model?.type}`);
    if (model.continuing_subword_prefix || model.end_of_word_suffix) throw new Error("Tokenizer: BPE subword prefixes/suffixes are not supported");
    if (model.dropout) throw new Error("Tokenizer: BPE dropout is not supported");
    this.vocab = new Map(Object.entries(model.vocab as Record<string, number>));
    this.idToToken = [];
    for (const [tok, id] of this.vocab) this.idToToken[id] = tok;
    this.ranks = new Map();
    (model.merges as (string | [string, string])[]).forEach((m, i) => {
      this.ranks.set(typeof m === "string" ? m : `${m[0]} ${m[1]}`, i);
    });
    this.unkId = model.unk_token != null ? (this.vocab.get(model.unk_token) ?? null) : null;
    if (model.ignore_merges) throw new Error("Tokenizer: ignore_merges is not supported");

    this.added = (json.added_tokens ?? []).map((t: Json) => ({ id: t.id, content: t.content, special: t.special, normalized: t.normalized }));
    for (const t of this.added) {
      this.addedById.set(t.id, t);
      this.idToToken[t.id] ??= t.content;
    }
    // Longest first, so "<EOS>" wins over "<".
    this.added.sort((a, b) => b.content.length - a.content.length);

    this.normalizers = normalizerChain(json.normalizer);
    const pre = preTokenizer(json.pre_tokenizer);
    this.preTokenize = pre.split;
    if (json.decoder && json.decoder.type !== "ByteLevel") throw new Error(`Tokenizer: decoder ${json.decoder.type} is not supported`);
    this.byteLevelDecode = json.decoder?.type === "ByteLevel" || pre.byteLevel;

    const post = json.post_processor;
    if (!post) this.template = null;
    else if (post.type === "TemplateProcessing") {
      this.template = {
        single: post.single.map((p: Json) => {
          if (p.Sequence) return p.Sequence.id;
          const name = p.SpecialToken.id;
          return post.special_tokens[name].ids[0] as number;
        }),
      };
    } else if (post.type === "ByteLevel") this.template = null;
    else throw new Error(`Tokenizer: post-processor ${post.type} is not supported`);
  }

  /** From the parsed contents of a `tokenizer.json`. */
  static fromJSON(json: object | string): Tokenizer {
    return new Tokenizer(typeof json === "string" ? JSON.parse(json) : json);
  }

  static async fromUrl(url: string): Promise<Tokenizer> {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Tokenizer: ${url}: ${res.status} ${res.statusText}`);
    return new Tokenizer(await res.json());
  }

  get vocabSize(): number {
    return this.idToToken.length;
  }

  tokenToId(token: string): number | undefined {
    return this.added.find((t) => t.content === token)?.id ?? this.vocab.get(token);
  }

  /** The vocabulary string of an id (byte-level tokens use GPT-2's printable byte chars). */
  tokenOf(id: number): string | undefined {
    return this.idToToken[id];
  }

  encode(text: string, { addSpecialTokens = true }: EncodeOptions = {}): number[] {
    const ids: number[] = [];
    // Added tokens matched on the raw text first, then normalized ones on normalized text.
    for (const seg of this.splitAdded(text, false)) {
      if (typeof seg === "number") {
        ids.push(seg);
        continue;
      }
      const normalized = this.normalizers.reduce((s, f) => f(s), seg);
      for (const sub of this.splitAdded(normalized, true)) {
        if (typeof sub === "number") ids.push(sub);
        else for (const word of this.preTokenize(sub)) ids.push(...this.bpe(word));
      }
    }
    if (!addSpecialTokens || !this.template) return ids;
    return this.template.single.flatMap((p) => (p === "A" ? ids : typeof p === "number" ? [p] : []));
  }

  decode(ids: number[], { skipSpecialTokens = true }: DecodeOptions = {}): string {
    const tokens: string[] = [];
    for (const id of ids) {
      const added = this.addedById.get(id);
      if (added?.special && skipSpecialTokens) continue;
      const tok = this.idToToken[id];
      if (tok !== undefined) tokens.push(tok);
    }
    if (!this.byteLevelDecode) return tokens.join(" ");
    // Like tokenizers' ByteLevel decoder: a token whose chars all map to bytes is decoded
    // through the table, anything else (e.g. a literal "\n" added token) as its UTF-8.
    const bytes: number[] = [];
    const utf8 = new TextEncoder();
    for (const tok of tokens) {
      const mapped: number[] = [];
      let ok = true;
      for (const ch of tok) {
        const b = UNICODE_TO_BYTE.get(ch);
        if (b === undefined) {
          ok = false;
          break;
        }
        mapped.push(b);
      }
      bytes.push(...(ok ? mapped : utf8.encode(tok)));
    }
    // ignoreBOM: a token that is U+FEFF must decode to it, as in tokenizers.
    return new TextDecoder("utf-8", { ignoreBOM: true }).decode(new Uint8Array(bytes));
  }

  private splitAdded(text: string, normalized: boolean): (string | number)[] {
    const tokens = this.added.filter((t) => t.normalized === normalized);
    if (!tokens.length) return text ? [text] : [];
    const out: (string | number)[] = [];
    let start = 0;
    let i = 0;
    while (i < text.length) {
      const hit = tokens.find((t) => text.startsWith(t.content, i));
      if (!hit) {
        i++;
        continue;
      }
      if (i > start) out.push(text.slice(start, i));
      out.push(hit.id);
      i += hit.content.length;
      start = i;
    }
    if (start < text.length) out.push(text.slice(start));
    return out;
  }

  private bpe(word: string): number[] {
    const cached = this.cache.get(word);
    if (cached) return cached;
    let parts = [...word];
    while (parts.length > 1) {
      let best = Infinity;
      let at = -1;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(`${parts[i]} ${parts[i + 1]}`);
        if (r !== undefined && r < best) {
          best = r;
          at = i;
        }
      }
      if (at < 0) break;
      const a = parts[at];
      const b = parts[at + 1];
      const merged: string[] = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) {
          merged.push(a + b);
          i++;
        } else merged.push(parts[i]);
      }
      parts = merged;
    }
    const ids: number[] = [];
    for (const p of parts) {
      const id = this.vocab.get(p);
      if (id !== undefined) ids.push(id);
      else if (this.unkId !== null) ids.push(this.unkId);
    }
    if (this.cache.size < 50_000) this.cache.set(word, ids);
    return ids;
  }
}

function normalizerChain(n: Json | null): ((s: string) => string)[] {
  if (!n) return [];
  switch (n.type) {
    case "Sequence":
      return n.normalizers.flatMap(normalizerChain);
    case "NFC":
    case "NFD":
    case "NFKC":
    case "NFKD":
      return [(s) => s.normalize(n.type)];
    case "Lowercase":
      return [(s) => s.toLowerCase()];
    case "Strip":
      return [(s) => (n.left ? s.trimStart() : s), (s) => (n.right ? s.trimEnd() : s)];
    default:
      throw new Error(`Tokenizer: normalizer ${n.type} is not supported`);
  }
}

// GPT-2's pattern, as used by tokenizers' ByteLevel pre-tokenizer.
const GPT2_SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function preTokenizer(p: Json | null): { split: (s: string) => string[]; byteLevel: boolean } {
  if (!p) return { split: (s) => [s], byteLevel: false };
  switch (p.type) {
    case "ByteLevel": {
      const utf8 = new TextEncoder();
      return {
        byteLevel: true,
        split: (s) => {
          if (p.add_prefix_space && !s.startsWith(" ")) s = " " + s;
          const words = p.use_regex === false ? [s] : (s.match(GPT2_SPLIT) ?? []);
          return words.map((w) => Array.from(utf8.encode(w), (b) => BYTE_TO_UNICODE[b]).join(""));
        },
      };
    }
    case "Whitespace":
      return { byteLevel: false, split: (s) => s.match(/\w+|[^\w\s]+/gu) ?? [] };
    case "Split": {
      // Llama 3 / Qwen / DeepSeek-V3 style: matches become their own pieces ("Isolated"), or
      // are dropped ("Removed"); the text between matches is kept as pieces too.
      if (p.invert) throw new Error("Tokenizer: inverted Split is not supported");
      if (p.behavior !== "Isolated" && p.behavior !== "Removed") throw new Error(`Tokenizer: Split behavior ${p.behavior} is not supported`);
      const src: string = p.pattern.Regex ?? p.pattern.String.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const re = new RegExp(src, "gu");
      const keep = p.behavior === "Isolated";
      return {
        byteLevel: false,
        split: (s) => {
          const out: string[] = [];
          let at = 0;
          for (const m of s.matchAll(re)) {
            if (!m[0]) continue;
            if (m.index > at) out.push(s.slice(at, m.index));
            if (keep) out.push(m[0]);
            at = m.index + m[0].length;
          }
          if (at < s.length) out.push(s.slice(at));
          return out;
        },
      };
    }
    case "Sequence": {
      const parts = p.pretokenizers.map(preTokenizer);
      return {
        byteLevel: parts.some((x: { byteLevel: boolean }) => x.byteLevel),
        split: (s) => parts.reduce((words: string[], x: { split: (s: string) => string[] }) => words.flatMap(x.split), [s]),
      };
    }
    default:
      throw new Error(`Tokenizer: pre-tokenizer ${p.type} is not supported`);
  }
}

/** GPT-2's reversible byte -> printable char table. */
const BYTE_TO_UNICODE: string[] = (() => {
  const keep: number[] = [];
  for (let b = 33; b <= 126; b++) keep.push(b);
  for (let b = 161; b <= 172; b++) keep.push(b);
  for (let b = 174; b <= 255; b++) keep.push(b);
  const table: string[] = [];
  let extra = 0;
  for (let b = 0; b < 256; b++) table[b] = String.fromCharCode(keep.includes(b) ? b : 256 + extra++);
  return table;
})();

const UNICODE_TO_BYTE = new Map(BYTE_TO_UNICODE.map((c, b) => [c, b]));
