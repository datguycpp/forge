#include "file.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <forge/formats/json.hpp>
#include <limits>
#include <string>
#include <system_error>

namespace forge::formats {
namespace detail {

RegularFile::RegularFile(const std::filesystem::path& path) {
  fd_ = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd_ < 0) {
    throw ParseError("cannot open '" + path.string() +
                     "': " + std::generic_category().message(errno));
  }
  struct stat st{};
  const char* why = nullptr;
  if (::fstat(fd_, &st) != 0) {
    why = "cannot stat";
  } else if (!S_ISREG(st.st_mode)) {
    why = "not a regular file";
  } else if (st.st_size < 0 ||
             static_cast<std::uint64_t>(st.st_size) >
                 std::numeric_limits<std::size_t>::max() / 2) {
    why = "file too large";
  }
  if (why != nullptr) {
    ::close(fd_);
    throw ParseError("'" + path.string() + "': " + why);
  }
  size_ = static_cast<std::size_t>(st.st_size);
}

RegularFile::~RegularFile() { ::close(fd_); }

}  // namespace detail

std::string read_text_file(const std::filesystem::path& path,
                           std::size_t max_bytes) {
  const detail::RegularFile file(path);
  if (file.size() > max_bytes) {
    throw ParseError("'" + path.string() + "': " + std::to_string(file.size()) +
                     " bytes exceeds the limit of " +
                     std::to_string(max_bytes));
  }
  std::string text(file.size(), '\0');
  std::size_t done = 0;
  while (done < text.size()) {
    const ssize_t got =
        ::read(file.fd(), text.data() + done, text.size() - done);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) {
      throw ParseError("'" + path.string() + "': read failed or file shrank");
    }
    done += static_cast<std::size_t>(got);
  }
  return text;
}

}  // namespace forge::formats
