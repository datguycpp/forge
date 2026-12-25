// Placeholder: the decoder is written separately (F-24).
#include <forge/accelerators/metal_decoder.hpp>

namespace forge::metal {

struct Decoder::Impl {};
Decoder::Decoder(std::shared_ptr<Context>, const models::DecoderConfig&,
                 const models::DecoderWeights&, const models::RunnerOptions&) {
  throw Unavailable("the Metal decoder is not implemented yet");
}
Decoder::~Decoder() = default;
std::size_t Decoder::bytes_required(const models::DecoderConfig&,
                                    const models::RunnerOptions&) {
  throw Unavailable("the Metal decoder is not implemented yet");
}
const models::DecoderConfig& Decoder::config() const { std::terminate(); }
Dim Decoder::capacity() const { std::terminate(); }
Dim Decoder::max_chunk() const { std::terminate(); }
Dim Decoder::length() const { std::terminate(); }
void Decoder::truncate(Dim) { std::terminate(); }
std::span<const float> Decoder::append(std::span<const std::int32_t>,
                                       const std::atomic<bool>*) {
  std::terminate();
}
models::RunnerStats Decoder::stats() const { std::terminate(); }
void Decoder::append_all_logits(std::span<const std::int32_t>,
                                std::span<float>) {
  std::terminate();
}

}  // namespace forge::metal
