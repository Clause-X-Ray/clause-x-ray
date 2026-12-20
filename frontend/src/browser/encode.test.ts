// Tokenisation, truncation and batching of the in-browser classifier, with a tiny
// hand-written BERT tokenizer (no model files) and a fake model.
import { Tokenizer } from "@huggingface/tokenizers";
import { describe, expect, it } from "vitest";

import { batches, encode, padBatch, predictProba, softmaxRows, type Batch } from "./encode";

const VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "die", "zahlung", "erfolgt", "per", "rechnung", ".", "##en"];
const special = (id: number) => ({
  id,
  content: VOCAB[id],
  single_word: false,
  lstrip: false,
  rstrip: false,
  normalized: false,
  special: true,
});

// The structure of a BERT tokenizer.json as `tokenizers` saves it (gbert's has the same
// components, with 31k word pieces and no lowercasing).
const TOKENIZER_JSON = {
  version: "1.0",
  truncation: null,
  padding: null,
  added_tokens: [0, 1, 2, 3].map(special),
  normalizer: { type: "BertNormalizer", clean_text: true, handle_chinese_chars: true, strip_accents: null, lowercase: true },
  pre_tokenizer: { type: "BertPreTokenizer" },
  post_processor: {
    type: "TemplateProcessing",
    single: [
      { SpecialToken: { id: "[CLS]", type_id: 0 } },
      { Sequence: { id: "A", type_id: 0 } },
      { SpecialToken: { id: "[SEP]", type_id: 0 } },
    ],
    pair: [
      { SpecialToken: { id: "[CLS]", type_id: 0 } },
      { Sequence: { id: "A", type_id: 0 } },
      { SpecialToken: { id: "[SEP]", type_id: 0 } },
      { Sequence: { id: "B", type_id: 1 } },
      { SpecialToken: { id: "[SEP]", type_id: 1 } },
    ],
    special_tokens: {
      "[CLS]": { id: "[CLS]", ids: [2], tokens: ["[CLS]"] },
      "[SEP]": { id: "[SEP]", ids: [3], tokens: ["[SEP]"] },
    },
  },
  decoder: { type: "WordPiece", prefix: "##", cleanup: true },
  model: {
    type: "WordPiece",
    unk_token: "[UNK]",
    continuing_subword_prefix: "##",
    max_input_chars_per_word: 100,
    vocab: Object.fromEntries(VOCAB.map((t, i) => [t, i])),
  },
};
const tok = new Tokenizer(TOKENIZER_JSON, { model_max_length: 512, do_lower_case: true });

describe("encode", () => {
  it("adds [CLS] and [SEP] and type ids 0", () => {
    expect(encode(tok, "Die Zahlung erfolgt per Rechnung.", 512)).toEqual({
      ids: [2, 4, 5, 6, 7, 8, 9, 3],
      typeIds: [0, 0, 0, 0, 0, 0, 0, 0],
    });
  });
  it("truncates like `tokenizers`: the first max_length - 2 pieces, then [SEP]", () => {
    const e = encode(tok, "die zahlung erfolgt per rechnung", 5);
    expect(e.ids).toEqual([2, 4, 5, 6, 3]);
    expect(e.typeIds).toEqual([0, 0, 0, 0, 0]);
    // Exactly at the limit: unchanged.
    expect(encode(tok, "die zahlung erfolgt", 5).ids).toEqual([2, 4, 5, 6, 3]);
  });
});

describe("batching", () => {
  it("sorts by length, stable, in chunks", () => {
    expect(batches([3, 1, 3, 2, 1], 2)).toEqual([[1, 4], [3, 0], [2]]);
  });
  it("pads with pad_token_id and masks the padding", () => {
    const b = padBatch([{ ids: [2, 4, 3], typeIds: [0, 0, 0] }, { ids: [2, 3], typeIds: [0, 0] }], [1, 0], 0);
    expect(b.shape).toEqual([2, 3]);
    expect(Array.from(b.inputIds, Number)).toEqual([2, 3, 0, 2, 4, 3]);
    expect(Array.from(b.attentionMask, Number)).toEqual([1, 1, 0, 1, 1, 1]);
    expect(Array.from(b.tokenTypeIds, Number)).toEqual([0, 0, 0, 0, 0, 0]);
  });
  it("softmax is shifted, so large logits do not overflow", () => {
    const [row] = softmaxRows([1000, 1000, 1000 - Math.log(2)], 1, 3);
    expect(row[0]).toBeCloseTo(0.4, 12);
    expect(row[2]).toBeCloseTo(0.2, 12);
  });
});

describe("predictProba", () => {
  it("returns rows in input order, whatever the batch order", async () => {
    const texts = ["die zahlung erfolgt per rechnung", "die", "zahlung erfolgt"];
    const seen: number[][] = [];
    // Fake model: logit 0 = number of real tokens, so each row tells its clause apart.
    const run = async (b: Batch) => {
      const [n, w] = b.shape;
      seen.push([n, w]);
      const out: number[] = [];
      for (let r = 0; r < n; r++) {
        let len = 0;
        for (let k = 0; k < w; k++) len += Number(b.attentionMask[r * w + k]);
        out.push(len, 0);
      }
      return out;
    };
    const probs = await predictProba(texts, tok, run, { nLabels: 2, padId: 0, maxLength: 512, batchSize: 2 });
    expect(seen).toEqual([[2, 4], [1, 7]]); // shortest two together, padded to 4 tokens
    const lens = [7, 3, 4];
    probs.forEach((row, i) => expect(row[0]).toBeCloseTo(1 / (1 + Math.exp(-lens[i])), 12));
  });
});
