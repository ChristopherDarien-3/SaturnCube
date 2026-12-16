# Working with text

Models take numbers, so documents have to be encoded first. `sc.TextModel` does that and then behaves like any other model:

```python
import saturncube as sc

clf = sc.TextModel("naive_bayes").fit(train_docs, train_labels)            # TF-IDF features
clf = sc.TextModel("mlp", vectorizer=sc.TextVectorizer(ngram_range=(1, 2), svd=100)).fit(train_docs, train_labels)
clf = sc.TextModel("transformer_encoder", hidden=32,
                   vectorizer=sc.TokenEncoder(max_len=64)).fit(train_docs, train_labels)   # integer token ids

clf.predict(new_docs); clf.predict_proba(new_docs); clf.evaluate(test_docs, test_labels)
clf.save("model.pt")                     # model + model.pt.text.json (the encoder, plain JSON)
clf = sc.TextModel.load("model.pt")
```

- **Routing.** Sequence and attention models (`lstm`, `gru`, `mamba`, `transformer_encoder`, ...) get padded integer ids
  and `vocab_size=` is filled in for you; every other model gets TF-IDF vectors, optionally reduced by a truncated SVD
  (`svd=k`). Override with `mode="tfidf"` or `mode="tokens"`.
- **No leakage.** The vocabulary, document frequencies and SVD directions are fitted on the documents given to `fit()`
  only; `val_data=(texts, labels)` is encoded with the training vocabulary and passed on to models that accept it.
- **The pieces are usable alone.** `TextVectorizer` and `TokenEncoder` have `fit` / `transform` / `save` / `load`
  (plain JSON, no pickle), so you can feed their output to anything, including `sc.benchmark`, though a vectorizer
  fitted on all documents before benchmarking lets test text influence the vocabulary and idf weights.
- **Not covered.** `bm25` and `bpe_tokenizer` are a retrieval index and a byte-level tokenizer, not classifiers, so
  `TextModel` does not use them. There is no stemming, stop-word list or subword tokenisation. TF-IDF matrices are dense,
  so keep `max_features` modest. The sequence models do not mask padding (id 0 is an ordinary learned token), so set
  `max_len` close to your typical document length. `naive_bayes` is Gaussian, which is not the usual choice for TF-IDF.
- **Tested on small synthetic corpora only,** not on real text collections yet.
