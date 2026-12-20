"""Shared helpers for the optional-integration tests.

The tiny model is built locally and saved to a temporary directory: the tests never download anything.
"""
import pytest


@pytest.fixture
def tiny_model_dir(tmp_path):
    """A random 2-label BERT classifier and a word-level tokenizer saved to a directory: no network, no download."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    torch.manual_seed(0)  # the same model every run: a random init made the training tests differ from run to run
    vocab = {"[UNK]": 0, "[PAD]": 1, "good": 2, "bad": 3, "movie": 4, "book": 5}
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]")
    path = str(tmp_path / "tiny")
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                     num_labels=2, id2label={0: "neg", 1: "pos"})
    BertForSequenceClassification(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return path
