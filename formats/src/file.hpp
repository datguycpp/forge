#pragma once

// Internal: the one way formats/ opens an untrusted path.

#include <cstddef>
#include <filesystem>
#include <utility>

namespace forge::formats::detail {

// How much of a path an error message shows.
inline constexpr std::size_t kPathBytes = 512;

// A descriptor of a regular file. The type and size are taken from the open
// descriptor, so they describe the file that is then read.
class RegularFile {
 public:
  // Throws ParseError when the path cannot be opened or is not a regular
  // file. Does not block on a FIFO.
  explicit RegularFile(const std::filesystem::path& path);
  ~RegularFile();
  RegularFile(const RegularFile&) = delete;
  RegularFile& operator=(const RegularFile&) = delete;

  int fd() const { return fd_; }
  std::size_t size() const { return size_; }  // at open time
  int release() noexcept { return std::exchange(fd_, -1); }

 private:
  int fd_ = -1;
  std::size_t size_ = 0;
};

}  // namespace forge::formats::detail
