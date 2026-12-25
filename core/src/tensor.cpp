#include <cstring>
#include <forge/quant.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <stdexcept>
#include <utility>

namespace forge {

// Reference-counted buffer behind every Tensor (ADR 0002 §1, §4). Owning
// storage deallocates through the allocator it was created with when the last
// Tensor sharing it is destroyed; external storage wraps caller memory and
// never owns it.
class Storage {
 public:
  Storage(Allocator* allocator, std::size_t bytes, std::size_t alignment,
          Device device)
      : ptr_(bytes == 0 ? nullptr : allocator->allocate(bytes, alignment)),
        bytes_(bytes),
        alignment_(alignment),
        allocator_(allocator),
        device_(device),
        read_only_(false) {}

  Storage(void* ptr, Device device, bool read_only)
      : ptr_(ptr),
        bytes_(0),
        alignment_(0),
        allocator_(nullptr),
        device_(device),
        read_only_(read_only) {}

  ~Storage() {
    if (allocator_ != nullptr && ptr_ != nullptr) {
      allocator_->deallocate(ptr_, bytes_, alignment_);
    }
  }

  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;

  void* data() const { return ptr_; }
  Device device() const { return device_; }
  bool read_only() const { return read_only_; }

 private:
  void* ptr_;
  std::size_t bytes_;
  std::size_t alignment_;
  Allocator* allocator_;
  Device device_;
  bool read_only_;
};

namespace {

// Bytes of a contiguous tensor; checks what a block dtype needs.
std::size_t contiguous_bytes(const std::vector<Dim>& sizes, DType dtype) {
  const Dim n = forge::numel(sizes);
  if (is_block_dtype(dtype)) {
    if (sizes.size() != 2) {
      throw std::invalid_argument("Tensor: a block dtype needs rank 2");
    }
    return quant::matrix_bytes(dtype, sizes[0], sizes[1]);
  }
  const std::size_t elem = dtype_size(dtype);
  if (static_cast<std::size_t>(n) >
      std::numeric_limits<std::size_t>::max() / elem) {
    throw std::overflow_error("Tensor: byte size overflows size_t");
  }
  return static_cast<std::size_t>(n) * elem;
}

}  // namespace

Tensor::Tensor(std::shared_ptr<Storage> storage, std::size_t byte_offset,
               DType dtype, std::vector<Dim> sizes, std::vector<Dim> strides)
    : storage_(std::move(storage)),
      byte_offset_(byte_offset),
      dtype_(dtype),
      sizes_(std::move(sizes)),
      strides_(std::move(strides)) {}

Tensor Tensor::empty(std::vector<Dim> sizes, DType dtype,
                     Allocator* allocator) {
  const std::size_t bytes = contiguous_bytes(sizes, dtype);
  std::vector<Dim> strides = row_major_strides(sizes);
  if (allocator == nullptr) allocator = &default_cpu_allocator();
  auto storage = std::make_shared<Storage>(allocator, bytes, kTensorAlignment,
                                           Device::CPU);
  return Tensor(std::move(storage), 0, dtype, std::move(sizes),
                std::move(strides));
}

Tensor Tensor::view(void* data, std::vector<Dim> sizes, DType dtype,
                    std::vector<Dim> strides, Device device) {
  return make_view(data, std::move(sizes), dtype, std::move(strides), device,
                   /*read_only=*/false);
}

Tensor Tensor::view(const void* data, std::vector<Dim> sizes, DType dtype,
                    std::vector<Dim> strides, Device device) {
  return make_view(const_cast<void*>(data), std::move(sizes), dtype,
                   std::move(strides), device, /*read_only=*/true);
}

Tensor Tensor::make_view(void* data, std::vector<Dim> sizes, DType dtype,
                         std::vector<Dim> strides, Device device,
                         bool read_only) {
  const Dim n = forge::numel(sizes);  // validates negative dims / overflow
  if (data == nullptr && n > 0) {
    throw std::invalid_argument("Tensor::view: null data for non-empty shape");
  }
  if (is_block_dtype(dtype)) {
    (void)contiguous_bytes(sizes, dtype);
    if (!strides.empty() && strides != row_major_strides(sizes)) {
      throw std::invalid_argument("Tensor::view: a block dtype has no strides");
    }
  }
  if (strides.empty()) {
    strides = row_major_strides(sizes);
  } else {
    // Rank, negative-stride and overflow checks only: the caller's buffer
    // size is unknown, so the span cannot be checked against it.
    (void)required_elements(sizes, strides);
  }
  auto storage = std::make_shared<Storage>(data, device, read_only);
  return Tensor(std::move(storage), 0, dtype, std::move(sizes),
                std::move(strides));
}

Device Tensor::device() const { return storage_->device(); }

Dim Tensor::numel() const { return forge::numel(sizes_); }

std::size_t Tensor::byte_size() const {
  return contiguous_bytes(sizes_, dtype_);
}

bool Tensor::is_contiguous() const {
  if (forge::numel(sizes_) == 0) return true;
  Dim expected = 1;
  for (std::size_t i = sizes_.size(); i-- > 0;) {
    if (sizes_[i] > 1 && strides_[i] != expected) return false;
    expected *= sizes_[i];
  }
  return true;
}

bool Tensor::is_read_only() const { return storage_->read_only(); }

void* Tensor::data() {
  if (storage_->read_only()) {
    throw std::invalid_argument("Tensor::data(): tensor is read-only");
  }
  return static_cast<std::byte*>(storage_->data()) + byte_offset_;
}

const void* Tensor::data() const {
  return static_cast<const std::byte*>(storage_->data()) + byte_offset_;
}

Tensor Tensor::contiguous(Allocator* allocator) const {
  if (is_contiguous()) return *this;
  const Dim n = forge::numel(sizes_);
  Tensor out = empty(sizes_, dtype_, allocator);
  if (n == 0) return out;

  const std::size_t elem = dtype_size(dtype_);
  const auto* src = static_cast<const std::byte*>(data());
  auto* dst = static_cast<std::byte*>(out.data());
  const std::size_t rank = sizes_.size();
  std::vector<Dim> index(rank, 0);
  Dim src_elem = 0;
  for (Dim i = 0; i < n; ++i) {
    std::memcpy(dst + static_cast<std::size_t>(i) * elem,
                src + static_cast<std::size_t>(src_elem) * elem, elem);
    for (std::size_t d = rank; d-- > 0;) {
      index[d] += 1;
      src_elem += strides_[d];
      if (index[d] < sizes_[d]) break;
      index[d] = 0;
      src_elem -= sizes_[d] * strides_[d];
    }
  }
  return out;
}

}  // namespace forge
