# ADR 0015: Chat template, generation loop and command-line program (F-21)

Status: accepted (F-21). Implemented in `text/` (`chat.hpp`) and `cli/` (executable `forge`).
The CLI stays in C++ (ADR 0007).

## Chat template

FORGE has no Jinja engine. `forge::text::ChatTemplate` renders what the
template of Qwen2.5-0.5B-Instruct renders for `system`, `user` and `assistant`
messages: the default system prompt when the first message is not a system
message, later system messages in place, and the open assistant turn. Tools and
tool messages are refused.

The whole template string is committed. A model directory is accepted for chat
only if `chat_template` in `tokenizer_config.json` is exactly that string, and
so is `chat_template.jinja` when the file exists (transformers would prefer
it). Otherwise chat refuses and says why; `--raw` still works. A difference of
one character refuses: there is no partial matching.

### Special tokens

`<|im_start|>` and `<|im_end|>` are inserted as ids. Roles and contents are
encoded with `parse_special = false`, so message text cannot open or close a
turn. **This differs from transformers on purpose**: `apply_chat_template`
parses special-token text inside a message.

Added tokens that are not special (`<tool_call>`, `</tool_call>`, the FIM and
repository markers) are recognised in message text, as in transformers. None of
them ends a turn, and FORGE gives them no meaning, so they are left as they
are.

Encoding piece by piece gives the ids of the whole string because every piece
boundary is a special token, where the tokenizer cuts anyway.

`--raw` passes the prompt to the tokenizer as it is, special tokens parsed, as
`tokenizer(text)` does: the user writes the whole prompt and may write the
control tokens.

## Generation loop

Prompt ids, then per new token: one forward pass, the logits of the last
position, the sampler, the stop checks, the stream decoder, the output. The
forward pass is behind `cli::LogitsSource`. The default source uses a KV cache
(ADR 0016): it runs only the ids the cache does not hold yet. `--no-cache`
runs the decoder over the whole sequence at every step, as Phase 4 did; both
give the same bits. Tests use a scripted source.

- **History** for the repetition penalty is the prompt and the generated ids.
- **Stops:** every EOS id of `generation_config.json` and of `config.json`
  (the union; `LoadedModel::eos_token_ids()` takes only the first of the two
  that has any), `--max-tokens` (default 512), the context limit, the memory
  limit, Ctrl-C, a closed output. The EOS id is among the output ids, as in
  transformers, and its text is not printed. No other special token is printed.
- **Stop strings are not implemented.**
- **Ids without a token.** The model has 151936 rows and the tokenizer knows
  151665 ids. An id beyond them can be sampled; it prints nothing, stays in the
  history and is shown by `--print-ids`. It is not in an interactive answer's
  text, so the next turn does not contain it.
- **Context.** Prompt plus new tokens stay within `max_position_embeddings`. A
  prompt that leaves no room for one token is refused before any work.
- **Memory.** The KV cache and the decoder's scratch grow with the length, and
  are capped together at half of the physical memory (there is no option).
  With `--no-cache` the cap holds the uncached workspace, which grows with the
  square of the length. A prompt that needs more is refused; an answer that
  would is cut short, and the reason says so. The weights and the tokenizer are not part of the cap.

Nothing is ever dropped to make a conversation fit. A turn that does not fit is
refused, the conversation is kept as it was, and the message offers `/reset`.

## Sampling defaults

`temperature`, `top_k`, `top_p` and `repetition_penalty` come from
`generation_config.json`; a flag overrides its value. A value the file does not
have is off (temperature 1, top-k 0, top-p 1, penalty 1). `do_sample: false`
means greedy unless `--temperature`, `--top-k` or `--top-p` is given. Unlike
transformers, an absent `do_sample` means sampling. The seed is random unless
given, and `--stats` prints it. One sampler serves a whole chat session.

The same seed, parameters and prompt give the same text on one machine, at any
thread count. Across machine types that is not promised (ADR 0013 §4).

## The program

- The answer goes to standard output, flushed per piece, followed by one
  newline. Everything else goes to standard error.
- `--prompt -` takes standard input byte for byte, a final newline included.
- Arguments are strict: unknown or repeated flags, missing values, and numbers
  with anything left over, out of range or too large for their type are usage
  errors, as is a prompt that is not UTF-8. `--flag=value` is not accepted.
- Exit codes: 0 success, 1 runtime error, 2 usage error. A closed standard
  output (`EPIPE`) is success, without a message.
- **Control characters.** When standard output is a terminal, C0 controls
  other than newline and tab, DEL and C1 controls in model output are written
  as visible escapes (`\x1b`, `\u009b`), so output cannot drive the terminal.
  A pipe or file gets the bytes unchanged. Bidirectional controls in model
  output are not escaped: they are ordinary in right-to-left text. Text quoted
  from files, paths and arguments in messages is escaped with
  `formats::printable` whatever the stream is.
- **Chat.** `/reset`, `/exit` and end of input. A line that is one word
  starting with `/` is taken for a command and not sent if unknown. Ctrl-C
  stops the answer, between two decoder layers at the latest; the part already
  shown stays in the history. Ctrl-C at the prompt exits with 0. Outside chat,
  Ctrl-C keeps its default action.

## Validation

`tools/compare_generation.py` compares with transformers 5.27.1.

**Rendering** (`chat`): 596 conversations without special-token text had the
same text and the same ids as `apply_chat_template`. 28 with it had the same
text, and the ids of the content encoded as plain text; all 28 differ from
transformers' ids, as intended.

**Greedy generation** (`greedy`): transformers 5.27.1, torch 2.16.0, float32,
eager attention, without and with its cache; `forge --greedy`, at most 64 new
tokens, on macOS arm64. 26 prompts at penalty 1.0 and 1.1: in all 52 runs the
prompt ids and the generated ids were those of both reference runs. "Gap" is
the smallest difference between the two best logits over the run, in
transformers without cache.

| Prompt | Form | Prompt tokens | New tokens | Gap, 1.0 | Gap, 1.1 |
|---|---|---|---|---|---|
| essay | chat | 41 | 64 | 0.0614 | 0.00128 |
| sky | chat | 45 | 64 | 0.0375 | 0.0105 |
| recipe | chat | 45 | 64 | 0.0102 | 0.0509 |
| chinese | chat | 40 | 64 | 0.00235 | 0.0596 |
| japanese | chat | 36 | 64 | 0.00746 | 0.0584 |
| korean | chat | 47 | 64 | 0.0106 | 0.00915 |
| french | chat | 49 | 17 (EOS) | 0.0422 | 0.0422 |
| german | chat | 47 | 64 | 0.0602 | 0.0299 |
| spanish | chat | 42 | 64 | 0.0224 | 0.0626 |
| russian | chat | 46 | 64 | 0.022 | 0.0632 |
| arabic | chat | 44 | 64 | 0.00219 | 0.00771 |
| python | chat | 50 | 64 | 0.055 | 0.00796 |
| cpp | chat | 44 | 64 | 0.121 | 0.0254 |
| list | chat | 38 | 64 | 0.0556 | 0.000717 |
| pirate | chat, system | 34 | 64 | 0.0691 | 0.0511 |
| teacher | chat, system | 39 | 64 | 0.0356 | 0.0416 |
| raw-english | raw | 7 | 64 | 0.0248 | 0.0274 |
| raw-chinese | raw | 11 | 64 | 0.000154 | 0.00553 |
| raw-code (C++) | raw | 22 | 64 | 0.0823 | 0.0935 |
| raw-python | raw | 13 | 64 | 0.192 | 0.0459 |
| raw-json | raw | 24 | 64 | 0.0528 | 0.0195 |
| raw-numbers | raw | 33 | 64 | 3.29 | 1.47 |
| raw-emoji | raw | 11 | 64 | 0.0229 | 0.0115 |
| raw-markdown | raw | 11 | 64 | 0.0708 | 0.0271 |
| raw-chatml | raw | 16 | 64 | 0.358 | 0.000816 |
| long | chat | 847 | 64 | 0.0142 | 0.0178 |

**Speed** of the uncached loop:
`docs/benchmarks/2026-12-25-uncached-generation.md`.

**CI** has no model. `tests/data/cli/` holds conversations rendered by
transformers over the tokenizer fixture, and ids and text transformers
generates with the tiny tied model; the tests run the real executable against
them. `fixtures` rewrites both.

## Not covered

Tools, stop strings, batching, other templates, an option for the memory cap,
Windows.

## Amendment (F-24): `--backend`

`--backend auto|cpu|metal`, default `auto` (ADR 0004). A Metal request that cannot
be met is an error before any model file is read. After a fallback the program says
so on standard error. `--no-cache` runs on the CPU, and together with
`--backend metal` it is a usage error. `--stats` names the backend and adds the
sequence memory, and on the GPU the shared and copied weight bytes, the completed
command buffers, the GPU time of the answer and the peak memory with GPU buffers,
which the resident set does not include.
