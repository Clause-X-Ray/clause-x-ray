// Tokenisation, truncation, batching and softmax for the in-browser model: the TypeScript
// side of OnnxClassifier.predict_proba (src/clause_xray/app/classifier.py).
//
// The Python classifier tokenises with the Rust `tokenizers` library (truncation at 512
// including [CLS]/[SEP], no padding), sorts the clauses by token count (stable), runs batches
// of 16 padded to the longest clause of the batch with pad_token_id, attention_mask 1 on real
// tokens and token_type_ids 0, and turns the logits into probabilities with a softmax shifted
// by the row maximum. Padding is masked, so the batch layout does not change a result, but
// the same layout keeps float rounding the same too. Kept free of onnxruntime so the logic
// can be tested in Node with a fake model.

export interface Encoded {
  ids: number[];
  typeIds: number[];
}

/** What encode() needs from @huggingface/tokenizers' Tokenizer. */
export interface TokenizerLike {
  encode(
    text: string,
    options?: { add_special_tokens?: boolean; return_token_type_ids?: boolean },
  ): { ids: number[]; token_type_ids?: number[] };
}

/**
 * Token ids of `text`, truncated like `tokenizers` with `enable_truncation(max_length)`.
 *
 * tokenizers.js has no truncation option. The Rust library truncates the sequence *before*
 * adding the special tokens, keeping room for them: for BERT's template "[CLS] $A [SEP]" the
 * first max_length - 2 word pieces, then [CLS] and [SEP]. Same here: encode without special
 * tokens, cut, and wrap with the special tokens the tokenizer adds around an empty text.
 */
export function encode(tok: TokenizerLike, text: string, maxLength: number): Encoded {
  const full = tok.encode(text, { return_token_type_ids: true });
  if (full.ids.length <= maxLength) {
    return { ids: full.ids, typeIds: full.token_type_ids ?? full.ids.map(() => 0) };
  }
  const empty = tok.encode("", { return_token_type_ids: true }).ids;
  // Only the single-sequence BERT template is supported: [CLS] at the start, [SEP] at the end.
  if (empty.length !== 2) throw new Error(`unexpected special tokens around a text: ${empty.length}`);
  const body = tok.encode(text, { add_special_tokens: false }).ids.slice(0, maxLength - 2);
  const ids = [empty[0], ...body, empty[1]];
  return { ids, typeIds: ids.map(() => 0) };
}

/** Indices in batches: stable sort by length, then chunks of `batchSize` (np.argsort kind="stable"). */
export function batches(lengths: number[], batchSize: number): number[][] {
  const order = lengths.map((_, i) => i).sort((a, b) => lengths[a] - lengths[b] || a - b);
  const out: number[][] = [];
  for (let s = 0; s < order.length; s += batchSize) out.push(order.slice(s, s + batchSize));
  return out;
}

export interface Batch {
  shape: [number, number];
  inputIds: BigInt64Array;
  attentionMask: BigInt64Array;
  tokenTypeIds: BigInt64Array;
}

/** Pad the encodings at `idx` to the longest of them (row-major int64 tensors, as ONNX wants). */
export function padBatch(enc: Encoded[], idx: number[], padId: number): Batch {
  const width = Math.max(...idx.map((j) => enc[j].ids.length));
  const n = idx.length;
  const inputIds = new BigInt64Array(n * width).fill(BigInt(padId));
  const attentionMask = new BigInt64Array(n * width);
  const tokenTypeIds = new BigInt64Array(n * width);
  idx.forEach((j, row) => {
    const { ids, typeIds } = enc[j];
    for (let k = 0; k < ids.length; k++) {
      inputIds[row * width + k] = BigInt(ids[k]);
      tokenTypeIds[row * width + k] = BigInt(typeIds[k]);
      attentionMask[row * width + k] = 1n;
    }
  });
  return { shape: [n, width], inputIds, attentionMask, tokenTypeIds };
}

/** Row-wise softmax of a [rows, cols] logits array, shifted by the row maximum. */
export function softmaxRows(logits: ArrayLike<number>, rows: number, cols: number): number[][] {
  const out: number[][] = [];
  for (let r = 0; r < rows; r++) {
    let max = -Infinity;
    for (let c = 0; c < cols; c++) max = Math.max(max, logits[r * cols + c]);
    const e = Array.from({ length: cols }, (_, c) => Math.exp(logits[r * cols + c] - max));
    const sum = e.reduce((a, b) => a + b, 0);
    out.push(e.map((x) => x / sum));
  }
  return out;
}

/** The model call: one padded batch in, flat logits [rows * labels] out. */
export type RunBatch = (batch: Batch) => Promise<ArrayLike<number>>;

/**
 * Probabilities for `texts`, in input order: tokenise, sort by length, run batches, softmax.
 * The structure of OnnxClassifier.predict_proba, with the model call passed in.
 */
export async function predictProba(
  texts: string[],
  tok: TokenizerLike,
  run: RunBatch,
  opts: { nLabels: number; padId: number; maxLength: number; batchSize: number },
): Promise<number[][]> {
  const enc = texts.map((t) => encode(tok, t, opts.maxLength));
  const probs: number[][] = new Array(texts.length);
  for (const idx of batches(enc.map((e) => e.ids.length), opts.batchSize)) {
    const logits = await run(padBatch(enc, idx, opts.padId));
    softmaxRows(logits, idx.length, opts.nLabels).forEach((row, k) => {
      probs[idx[k]] = row;
    });
  }
  return probs;
}
