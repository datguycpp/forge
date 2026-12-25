#pragma once

#include <cstddef>
#include <cstdint>
#include <forge/accelerators/metal.hpp>
#include <forge/dtype.hpp>
#include <forge/shape.hpp>
#include <functional>
#include <memory>
#include <optional>
#include <string>

// Internal: the kernels, for the Metal decoder and for the kernel tests.
// Plain C++, no Metal type.

namespace forge::metal {

// Bytes inside an allocation of Context::allocator(): the buffer and an offset.
// Borrowed: the allocation must stay alive until the commands that use it ran.
struct Ref {
  void* buffer = nullptr;  // id<MTLBuffer>, not retained
  std::size_t offset = 0;

  explicit operator bool() const { return buffer != nullptr; }
  Ref floats(Dim n) const {
    return {buffer, offset + static_cast<std::size_t>(n) * sizeof(float)};
  }
};

// A weight matrix [in, out] and how it is stored (ADR 0018). F32 converts.
struct Weight {
  Ref ref;
  DType dtype = DType::F32;

  Weight() = default;
  Weight(Ref r, DType d = DType::F32) : ref(r), dtype(d) {}
};

// Where `bytes` bytes at `p` live, or nullopt when any of them is outside the
// context's allocations.
std::optional<Ref> find(const Context& context, const void* p,
                        std::size_t bytes);

// One command buffer with one compute encoder. Every kernel sees what the ones
// before it wrote, unless overlap() says that it need not. Matrices are
// row-major and packed. Sizes are checked (std::invalid_argument for a size
// below 1 or one that does not fit in 32 bits); the caller guarantees that the
// Refs are large enough and that an output overlaps no input unless said
// otherwise.
//
// CPU writes must be finished before run(); outputs may be read by the CPU
// after run() returned. No kernel reads or writes outside the given sizes.
class Commands {
 public:
  explicit Commands(Context& context);
  ~Commands();  // without run(): nothing is executed
  Commands(const Commands&) = delete;
  Commands& operator=(const Commands&) = delete;

  // out[m, n] = a[m, k] @ w[k, n], plus bias[n] on every row if given: the sum
  // over k first, then one rounded addition. w may have any dtype; its values
  // are exact in F32, and the result is within the same bound of the exact
  // product. The input stays F32 (the CPU quantizes it for Q8 and Q4). Any m,
  // k and n: padding of a block format is not read as data and its columns are
  // not written.
  void matmul(Ref a, Weight w, Ref out, Dim m, Dim k, Dim n, Ref bias = {});

  // out[i, j] = table[j, ids[i]] with table [d, vocab] and m 32-bit ids, which
  // the caller has checked. Exact for every dtype.
  void gather(Weight table, Ref ids, Ref out, Dim m, Dim d, Dim vocab);

  // For each row x of [m, d]: out = x / sqrt(mean(x^2) + eps) * gain.
  void norm(Ref x, Ref gain, Ref out, Dim m, Dim d, float eps);

  // In place on x [m, heads, 2 * half]: the half-split rotation of ADR 0005 of
  // row i with table rows first + i of cos and sin [positions, half], then
  // times `scale`.
  //   x1' = (x1 cos - x2 sin) scale,  x2' = (x2 cos + x1 sin) scale
  void rope(Ref x, Ref cos, Ref sin, Dim m, Dim heads, Dim half, Dim first,
            float scale);

  // Causal attention of m new positions whose keys and values are already in
  // the cache. q and out are [m, heads, d_head]; keys and values are
  // [positions, kv_heads, d_head]. For row i and head h, with g = h / (heads /
  // kv_heads):
  //   out[i, h] = softmax(q[i, h] . keys[0 .. past + i, g]) @ values[.., g]
  // d_head <= 256. Weights are relative to the largest score so far, so no exp
  // overflows.
  void attention(Ref q, Ref keys, Ref values, Ref out, Dim m, Dim past,
                 Dim heads, Dim kv_heads, Dim d_head);

  // out[i] = gate[i] * (1 / (1 + exp(-gate[i]))) * up[i]
  void swiglu(Ref gate, Ref up, Ref out, Dim n);

  // a[i] += b[i]
  void add(Ref a, Ref b, Dim n);

  // The next kernel may run at the same time as the one before it (and as those
  // that one overlaps): it neither reads nor writes what they write, nor writes
  // what they read.
  void overlap();

  // Commits, waits until the GPU is done, and adds to `counters`. Throws
  // DeviceError when the command buffer did not complete; `counters` is then
  // unchanged. Call once.
  void run(GpuCounters& counters);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Failures that cannot be produced on demand, for the tests of what follows
// them.
struct TestHooks {
  // Compiled instead of the kernels when not empty.
  std::string source;
  // allocate() behaves as if Metal had refused a buffer above this many bytes.
  std::size_t refuse_buffers_above = static_cast<std::size_t>(-1);
  // Asked after each completed command buffer; true makes run() treat it as
  // failed, with an error made up by the hook's caller.
  std::function<bool()> fail_command_buffer;
  // create() behaves as on a machine without a Metal device.
  bool no_device = false;
  // Go on with a device that lacks the required GPU family, to see how far it
  // gets.
  bool any_family = false;
};
std::shared_ptr<Context> create_context_for_test(const TestHooks& hooks);

// The Apple GPU families the device reports, as " 1 2 3"; "" without a device.
std::string apple_families();

}  // namespace forge::metal
