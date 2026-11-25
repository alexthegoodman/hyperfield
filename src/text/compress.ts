// Engram's tokenizer compression (deepseek-ai/Engram engram_demo_v1.py `CompressedTokenizer`):
// token ids whose decoded text is the same after normalization share one id, so the n-gram
// hash sees "Apple", " apple" and "APPLE" as the same token.

/** What compressVocab needs from a tokenizer (hf.text.Tokenizer fits). */
export interface VocabSource {
  readonly vocabSize: number;
  decode(ids: number[], opts: { skipSpecialTokens: boolean }): string;
  tokenOf(id: number): string | undefined;
}

export interface CompressedVocab {
  /** Raw id -> compressed id. */
  lookup: Int32Array;
  /** Number of compressed ids. */
  size: number;
  /** The normalized text of each compressed id. */
  keys: string[];
}

const SENTINEL = "";

/**
 * The demo's normalizer: NFKC, NFD, strip accents, lowercase, collapse whitespace runs to one
 * space, strip - except that text which is a single space stays a space.
 */
export function engramNormalize(text: string): string {
  // tokenizers' StripAccents drops every combining mark (Mn, Mc and Me), not only Mn.
  let s = text.normalize("NFKC").normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();
  s = s.replace(/[ \t\r\n]+/g, " ");
  if (s === " ") s = SENTINEL;
  // Rust's char::is_whitespace (Unicode White_Space); JS trim() also strips U+FEFF.
  return s.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, "").replaceAll(SENTINEL, " ");
}

/** Map every token to the first token with the same normalized text (tokens that decode to U+FFFD keep their own key). */
export function compressVocab(tok: VocabSource): CompressedVocab {
  const lookup = new Int32Array(tok.vocabSize);
  const index = new Map<string, number>();
  const keys: string[] = [];
  for (let id = 0; id < tok.vocabSize; id++) {
    const text = tok.decode([id], { skipSpecialTokens: false });
    let key: string;
    if (text.includes("�")) key = tok.tokenOf(id) ?? text;
    else key = engramNormalize(text) || text;
    let nid = index.get(key);
    if (nid === undefined) {
      nid = keys.length;
      index.set(key, nid);
      keys.push(key);
    }
    lookup[id] = nid;
  }
  return { lookup, size: keys.length, keys };
}
