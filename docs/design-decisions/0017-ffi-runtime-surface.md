# ADR 0017: The runtime surface of the C ABI (R-6)

Status: accepted (R-6). Amends ADR 0007 §3 and §7b; its boundary (sessions, not
ops) and its ownership rule (the allocating language frees) are unchanged.
`ffi/include/forge_ffi.h` is the contract; this file says why it looks that way.

## What crosses

Load a model, create a session, prefill, decode, sample, cancel, free. Token
ids go in and out, and logits can be read. Text does not cross: tokenizer and
chat template stay behind the command-line program until the server phase needs
them.

A session is one `KvCache`, one `CachedDecoder` (ADR 0016), one sampler
(ADR 0013) and the ids it holds. The ids are kept in C++ because the repetition
penalty needs them; keeping them in Rust would send the whole history across at
every step. The cache and the ids always have the same length, also after a
cancelled prefill.

19 functions, under the limit of about 20 after which ADR 0007 §3 wants code
generation reconsidered. The Rust declarations stay hand-written: `bindgen`
would add libclang to every build. Instead both sides assert the size and field
offsets of every struct at compile time.

## Decisions

**Loans are values.** The first version allocated a record per loan and kept
all of them until the session was freed, so that a stale handle could be
examined safely: 16 bytes and a list entry for every generated token. A loan is
now `{session_id, generation}`, passed by value together with the session.
There is nothing to free, a stale loan is a comparison of two numbers, and a
copied or invented one is refused instead of dereferenced. Session ids come
from a process-wide counter, so a loan cannot match a later session that
happens to reuse the address.

**The view goes one way.** The first version lent out a view the caller had
supplied, because there was no backend. Now C++ supplies it and the caller
only returns the loan. The view check stays as `forge_view_check`; the Rust
wrapper runs it before it turns a view into a slice.

**Sampling takes the loan.** `forge_session_sample` consumes the loan and does
not append the token. Appending happens in `forge_session_decode`, so the
caller can stop at an end token without paying for a step whose logits nobody
wants.

**Cancellation has its own handle.** If cancelling took a session, the
cancelling thread could reach one that was just freed. The flag stays set until
the caller clears it, so a cancellation that arrives just before a call is not
lost. Clearing is explicit for the same reason.

**The model is shared.** `forge_model_free` releases the caller's handle; the
weights live until the last session is gone. The alternatives were undefined
behaviour or an error the caller must handle. Rust sessions therefore carry no
lifetime and can move into a task.

**A session allocates when it is created, and then never.** This keeps
out-of-memory at one place and is tested with a counting allocator.

**New status codes:** `FORGE_CANCELLED`, `FORGE_CAPACITY` and
`FORGE_BAD_MODEL`. A scheduler reacts to each of them differently (drop the
request, truncate or refuse it, give up on the model), so they must not have to
be told apart by message text.

## Overhead

ADR 0007 §5 allows the boundary 1% of a decode step. A difference between two
timed decode loops cannot show that: the noise of a decode step is larger. The
benchmark therefore times the boundary's own calls for one step, with the model
work taken out, and divides by the measured step time.

## Not here

Several sequences in one session, sharing a prefix between sessions, and
batching belong to the later runtime phases. Two calls on one session at the
same time are the caller's error and are not detected; the Rust wrapper makes
them impossible with `&mut self`.
