"""A tiny, randomly initialised BERT classifier with the app's 22 topics, built in seconds.

Used by the ONNX and desktop tests (and to prove the desktop packaging) so the whole pipeline
export -> quantize -> load -> classify -> package runs offline without the real 440 MB model,
and without running the real model (project rule: real runs are started by the user).

The tokenizer is a real WordPiece tokenizer trained on a few German sentences and saved the
way transformers saves gbert's (tokenizer.json + tokenizer_config.json), so the test of
"transformers' tokenizer and the ``tokenizers`` library give the same ids" means something.
"""

from __future__ import annotations

from pathlib import Path

from clause_xray.app import topics

CORPUS = [
    "Diese Allgemeinen Geschäftsbedingungen gelten für alle Bestellungen im Shop.",
    "Die Zahlung erfolgt per Rechnung, Lastschrift oder PayPal.",
    "Sie haben das Recht, binnen vierzehn Tagen ohne Angabe von Gründen den Vertrag zu widerrufen.",
    "Die Lieferung erfolgt innerhalb von drei bis fünf Werktagen.",
    "Es gilt das gesetzliche Mängelhaftungsrecht. Wir haften für Vorsatz und grobe Fahrlässigkeit.",
    "Die Ware bleibt bis zur vollständigen Bezahlung unser Eigentum.",
    "Sollte eine Bestimmung unwirksam sein, bleibt der Vertrag im Übrigen wirksam.",
    "Es gilt das Recht der Bundesrepublik Deutschland. Gerichtsstand ist Berlin.",
    "Alle Preise verstehen sich inklusive der gesetzlichen Mehrwertsteuer zuzüglich Versandkosten.",
]


def make_tiny_bert(out_dir: Path, seed: int = 0, layers: int = 2, hidden: int = 32) -> Path:
    """Write a tiny BertForSequenceClassification and its tokenizer to ``out_dir``.

    ``initializer_range`` is large on purpose: with BERT's default (0.02) a random model
    gives almost uniform probabilities, and "int8 agrees with fp32" would then be decided by
    rounding noise between near-equal logits. Larger weights give clear decisions.
    """
    import torch
    from tokenizers import (
        Tokenizer,
        models,
        normalizers,
        pre_tokenizers,
        processors,
        trainers,
    )
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        BertTokenizerFast,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    # gbert: cased, accents kept (tokenizer_config: do_lower_case false, strip_accents false).
    tok.normalizer = normalizers.BertNormalizer(lowercase=False, strip_accents=False)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(CORPUS * 3, trainers.WordPieceTrainer(vocab_size=400, special_tokens=specials))
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)]
    )
    fast = BertTokenizerFast(tokenizer_object=tok, model_max_length=512, do_lower_case=False)
    fast.save_pretrained(out_dir)

    labels = list(topics.ALL_TOPICS)
    config = BertConfig(
        vocab_size=tok.get_vocab_size(),
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=2,
        intermediate_size=2 * hidden,
        max_position_embeddings=512,
        initializer_range=0.3,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={lab: i for i, lab in enumerate(labels)},
        pad_token_id=tok.token_to_id("[PAD]"),
    )
    torch.manual_seed(seed)
    BertForSequenceClassification(config).eval().save_pretrained(out_dir)
    return out_dir
