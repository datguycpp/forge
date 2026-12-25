// `forge`: the POSIX side of the command-line program.
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <forge/cli/app.hpp>
#include <span>
#include <string>

namespace {

using forge::cli::Read;

// Ctrl-C sets the flag, for a running generation, and writes to the pipe, for a
// read that is waiting. Both are safe in a signal handler, on any thread.
std::atomic<bool> interrupted{false};
int wake_pipe[2] = {-1, -1};
static_assert(std::atomic<bool>::is_always_lock_free);

extern "C" void on_interrupt(int) {
  const int saved = errno;
  interrupted.store(true);
  const char byte = 0;
  [[maybe_unused]] const ssize_t n = ::write(wake_pipe[1], &byte, 1);
  errno = saved;
}

int write_all(int fd, std::string_view text, bool stop_on_interrupt) {
  while (!text.empty()) {
    const ssize_t n = ::write(fd, text.data(), text.size());
    if (n >= 0) {
      text.remove_prefix(static_cast<std::size_t>(n));
    } else if (errno != EINTR) {
      return errno;
    } else if (stop_on_interrupt && interrupted.load()) {
      return EINTR;
    }
  }
  return 0;
}

class PosixIo final : public forge::cli::Io {
 public:
  int write_out(std::string_view text) override {
    return write_all(STDOUT_FILENO, text, true);
  }
  void write_err(std::string_view text) override {
    write_all(STDERR_FILENO, text, false);  // nowhere left to report a failure
  }

  Read read_all(std::string& into, std::size_t max_bytes) override {
    into = std::move(buffer_);
    buffer_.clear();
    for (;;) {
      if (into.size() > max_bytes) return Read::TooLong;
      const Read r = fill(into);
      if (r == Read::End) return Read::Ok;
      if (r != Read::Ok) return r;
    }
  }

  Read read_line(std::string& into, std::size_t max_bytes) override {
    bool too_long = false;
    for (;;) {
      const std::size_t newline = buffer_.find('\n');
      if (newline != std::string::npos) {
        into = buffer_.substr(0, newline);
        buffer_.erase(0, newline + 1);
        return too_long || into.size() > max_bytes ? Read::TooLong : Read::Ok;
      }
      if (buffer_.size() > max_bytes) {
        too_long = true;  // drop the rest of the line
        buffer_.clear();
      }
      const Read r = fill(buffer_);
      if (r == Read::End && (!buffer_.empty() || too_long)) {
        into = std::move(buffer_);
        buffer_.clear();
        return too_long ? Read::TooLong : Read::Ok;
      }
      if (r != Read::Ok) return r;
    }
  }

  bool out_is_terminal() const override { return ::isatty(STDOUT_FILENO); }
  bool in_is_terminal() const override { return ::isatty(STDIN_FILENO); }

  const std::atomic<bool>* catch_interrupts() override {
    if (::pipe(wake_pipe) != 0) return &interrupted;  // Ctrl-C then kills
    for (const int fd : wake_pipe) {
      ::fcntl(fd, F_SETFL, O_NONBLOCK);
      ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    struct sigaction action{};
    action.sa_handler = on_interrupt;
    sigemptyset(&action.sa_mask);
    ::sigaction(SIGINT, &action, nullptr);
    return &interrupted;
  }

  void clear_interrupt() override {
    // Clear the flag before draining the pipe: a signal arriving in between
    // may have its wake byte drained, but `interrupted` stays true so fill()
    // notices it before polling. The reverse order loses the flag, and
    // sigprocmask would not block delivery to a worker thread.
    interrupted.store(false);
    char drain[64];
    while (wake_pipe[0] >= 0 && ::read(wake_pipe[0], drain, sizeof drain) > 0) {
    }
  }

 private:
  // Appends what standard input has next.
  Read fill(std::string& into) {
    for (;;) {
      if (interrupted.load()) return Read::Interrupted;
      pollfd fds[2] = {{STDIN_FILENO, POLLIN, 0}, {wake_pipe[0], POLLIN, 0}};
      // A negative descriptor is ignored by poll.
      if (::poll(fds, 2, -1) < 0) {
        if (errno == EINTR) continue;
        return Read::Failed;
      }
      if (fds[1].revents != 0) return Read::Interrupted;
      char chunk[4096];
      const ssize_t n = ::read(STDIN_FILENO, chunk, sizeof chunk);
      if (n > 0) {
        into.append(chunk, static_cast<std::size_t>(n));
        return Read::Ok;
      }
      if (n == 0) return Read::End;
      if (errno != EINTR && errno != EAGAIN) return Read::Failed;
    }
  }

  std::string buffer_;
};

}  // namespace

int main(int argc, char** argv) {
  // A closed pipe is reported by write() instead of killing the process.
  ::signal(SIGPIPE, SIG_IGN);
  PosixIo io;
  forge::cli::Options options;
  const std::span<const char* const> args(
      argv + 1, static_cast<std::size_t>(argc > 0 ? argc - 1 : 0));
  if (const auto error = forge::cli::parse_options(args, options)) {
    io.write_err("forge: " + *error + "\nTry 'forge --help'.\n");
    return 2;
  }
  return forge::cli::run(options, io);
}
