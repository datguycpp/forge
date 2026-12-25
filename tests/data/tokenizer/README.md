# Tokenizer test data

## Origin

Derived from the tokenizer files of **Qwen2.5-0.5B-Instruct**
(`Qwen/Qwen2.5-0.5B-Instruct` on Hugging Face), revision
`7ae557604adf67be50417f59c2c2f167def9a775`. The `tokenizer.json` used has
SHA-256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`.

Copyright 2024 Alibaba Cloud. Licensed under the Apache License, Version 2.0;
the licence text is in [`LICENSE`](LICENSE) in this directory.

## Changes from the original

- `tokenizer.json`: **vocabulary and merges cut, ids renumbered.** The added
  tokens are the model's, with new ids. The other settings are unchanged.
- `rules_tokenizer.json`: the model's pipeline settings with a vocabulary of the
  256 single bytes, no merges, and made-up added tokens.
- `cases.json`, `qwen_cases.json`, `rules_cases.json`: test inputs written for
  FORGE, with the ids and text the `tokenizers` library returns for them.
- `unicode_digests.json`: digests of that library's Unicode behaviour.

All files except this one and `LICENSE` are written by
`tools/make_tokenizer_fixture.py`; regenerate them, do not edit them.
