#include "forge/cli/options.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <forge/formats/printable.hpp>
#include <limits>
#include <set>

namespace forge::cli {
namespace {

using formats::printable;

// Length of the well-formed UTF-8 character at `i`, or 0.
std::size_t utf8_length(std::string_view s, std::size_t i) {
  const auto byte = [&](std::size_t k) {
    return static_cast<unsigned char>(s[k]);
  };
  const unsigned char lead = byte(i);
  if (lead < 0x80) return 1;
  std::size_t n = 0;
  unsigned char low = 0x80, high = 0xBF;  // of the second byte
  if (lead >= 0xC2 && lead <= 0xDF) {
    n = 2;
  } else if (lead >= 0xE0 && lead <= 0xEF) {
    n = 3;
    if (lead == 0xE0) low = 0xA0;
    if (lead == 0xED) high = 0x9F;
  } else if (lead >= 0xF0 && lead <= 0xF4) {
    n = 4;
    if (lead == 0xF0) low = 0x90;
    if (lead == 0xF4) high = 0x8F;
  }
  if (n == 0 || s.size() - i < n) return 0;
  if (byte(i + 1) < low || byte(i + 1) > high) return 0;
  for (std::size_t k = 2; k < n; ++k) {
    if (byte(i + k) < 0x80 || byte(i + k) > 0xBF) return 0;
  }
  return n;
}

std::string hex(const char* prefix, unsigned value, int digits) {
  std::string out = prefix;
  for (int shift = 4 * (digits - 1); shift >= 0; shift -= 4) {
    out += "0123456789abcdef"[(value >> shift) & 15];
  }
  return out;
}

bool digits_only(std::string_view s) {
  return !s.empty() && s.find_first_not_of("0123456789") == s.npos;
}

std::optional<std::uint64_t> unsigned_number(std::string_view s,
                                             std::uint64_t max) {
  if (!digits_only(s)) return std::nullopt;
  std::uint64_t value = 0;
  for (const char c : s) {
    const unsigned digit = static_cast<unsigned>(c - '0');
    if (value > (max - digit) / 10) return std::nullopt;
    value = value * 10 + digit;
  }
  return value;
}

bool is_zero_text(std::string_view s) {
  const std::string_view mantissa = s.substr(0, s.find_first_of("eE"));
  return mantissa.find_first_of("123456789") == std::string_view::npos;
}

// A decimal number checked as double before narrowing to F32: no hex, inf,
// nan, blanks or trailing characters, nothing that overflows F32, and nothing
// non-zero that rounds to 0 as F32. The program never calls setlocale, so
// std::strtod reads the C locale.
std::optional<double> decimal(const std::string& s) {
  if (s.empty() || s.find_first_not_of("0123456789.eE+-") != s.npos) {
    return std::nullopt;
  }
  char* end = nullptr;
  errno = 0;
  const double value = std::strtod(s.c_str(), &end);
  if (end != s.c_str() + s.size()) return std::nullopt;
  if (!std::isfinite(value) ||
      std::fabs(value) > std::numeric_limits<float>::max()) {
    return std::nullopt;
  }
  if (static_cast<float>(value) == 0.0f && !is_zero_text(s)) {
    return std::nullopt;
  }
  return value;
}

}  // namespace

bool is_valid_utf8(std::string_view bytes) {
  for (std::size_t i = 0; i < bytes.size();) {
    const std::size_t n = utf8_length(bytes, i);
    if (n == 0) return false;
    i += n;
  }
  return true;
}

std::string terminal_safe(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    const auto c = static_cast<unsigned char>(text[i]);
    if ((c < 0x20 && c != '\n' && c != '\t') || c == 0x7F) {
      out += hex("\\x", c, 2);
    } else if (c == 0xC2 && i + 1 < text.size() &&
               static_cast<unsigned char>(text[i + 1]) < 0xA0) {
      out += hex("\\u", static_cast<unsigned char>(text[++i]), 4);
    } else {
      out += static_cast<char>(c);
    }
  }
  return out;
}

std::string_view usage_text() {
  return R"(usage: forge --model DIR [options]

With --prompt, prints one answer. Without it, starts a chat: /reset forgets the
conversation, /exit or end of input leaves, Ctrl-C stops the current answer and
at the prompt exits.

  --model DIR              model directory (required)
  --prompt TEXT            prompt; "-" reads it from standard input
  --raw                    continue the prompt as it is, without the chat template
  --system TEXT            system message of the chat
  --max-tokens N           at most N new tokens per answer (default 512)
  --temperature X          0 is greedy
  --top-k N                0 is off
  --top-p X                in (0, 1]; 1 is off
  --repetition-penalty X   above 0; 1 is off
  --greedy                 take the most likely token
  --seed N                 sampling seed (default: random)
  --threads N              compute threads, 1 to 1024
  --backend NAME           auto (default), cpu or metal
  --weights NAME           auto (default), f32, bf16, int8 or int4; auto keeps
                           what the files hold; int8 and int4 change the output
                           (int4 clearly)
  --no-cache               recompute the whole sequence at every step (slow,
                           on the CPU with f32 weights; same output as
                           --backend cpu --weights f32)
  --stats                  report timing, memory and seed on standard error
  --print-ids              report token ids on standard error
  --version                print the version
  --help                   print this text

Sampling defaults come from the model's generation_config.json. The answer goes
to standard output, everything else to standard error. Exit codes: 0 success,
1 runtime error, 2 usage error.
)";
}

std::optional<std::string> parse_options(std::span<const char* const> args,
                                         Options& out) {
  out = Options{};
  std::set<std::string> seen;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string flag = args[i];
    if (flag == "--help") {
      out.help = true;
      return std::nullopt;
    }
    if (flag == "--version") {
      out.version = true;
      return std::nullopt;
    }
    bool* toggle = flag == "--raw"         ? &out.raw
                   : flag == "--greedy"    ? &out.greedy
                   : flag == "--stats"     ? &out.stats
                   : flag == "--print-ids" ? &out.print_ids
                   : flag == "--no-cache"  ? &out.no_cache
                                           : nullptr;
    const bool takes_value =
        flag == "--model" || flag == "--prompt" || flag == "--system" ||
        flag == "--max-tokens" || flag == "--temperature" ||
        flag == "--top-k" || flag == "--top-p" ||
        flag == "--repetition-penalty" || flag == "--seed" ||
        flag == "--threads" || flag == "--backend" || flag == "--weights";
    if (toggle == nullptr && !takes_value) {
      return "unknown argument '" + printable(flag) + "'";
    }
    if (!seen.insert(flag).second) return flag + " is given twice";
    if (toggle != nullptr) {
      *toggle = true;
      continue;
    }
    if (i + 1 == args.size()) return flag + " needs a value";
    const std::string value = args[++i];
    const auto bad = [&](const char* expected) {
      return flag + " needs " + expected + ", not '" + printable(value) + "'";
    };

    if (flag == "--model") {
      if (value.empty()) return bad("a directory");
      out.model = value;
    } else if (flag == "--prompt" || flag == "--system") {
      if (!is_valid_utf8(value)) return flag + " is not valid UTF-8";
      (flag == "--prompt" ? out.prompt : out.system) = value;
    } else if (flag == "--max-tokens") {
      const auto n = unsigned_number(value, 1u << 30);
      if (!n || *n == 0) return bad("a whole number from 1 to 1073741824");
      out.max_tokens = static_cast<std::int64_t>(*n);
    } else if (flag == "--top-k") {
      const auto n = unsigned_number(value, std::numeric_limits<int>::max());
      if (!n) return bad("a whole number from 0 to 2147483647");
      out.top_k = static_cast<int>(*n);
    } else if (flag == "--seed") {
      const auto n =
          unsigned_number(value, std::numeric_limits<std::uint64_t>::max());
      if (!n) return bad("a whole number from 0 to 18446744073709551615");
      out.seed = *n;
    } else if (flag == "--threads") {
      const auto n = unsigned_number(value, 1024);
      if (!n || *n == 0) return bad("a whole number from 1 to 1024");
      out.threads = static_cast<int>(*n);
    } else if (flag == "--backend") {
      const auto choice = accelerators::parse_backend(value);
      if (!choice) return bad("auto, cpu or metal");
      out.backend = *choice;
    } else if (flag == "--weights") {
      const auto type = models::parse_weight_type(value);
      if (!type) return bad("auto, f32, bf16, int8 or int4");
      out.weights = *type;
    } else if (flag == "--temperature") {
      const auto x = decimal(value);
      if (!x || value[0] == '-' || !(*x >= 0.0)) {
        return bad("a number of 0 or more");
      }
      out.temperature = static_cast<float>(*x);
    } else if (flag == "--top-p") {
      const auto x = decimal(value);
      if (!x || !(*x > 0.0 && *x <= 1.0)) return bad("a number in (0, 1]");
      out.top_p = static_cast<float>(*x);
    } else {
      const auto x = decimal(value);
      if (!x || !(*x > 0.0)) return bad("a number above 0");
      out.repetition_penalty = static_cast<float>(*x);
    }
  }
  if (out.model.empty()) return std::string("--model is required");
  if (out.raw && !out.prompt) return std::string("--raw needs --prompt");
  if (out.raw && out.system) {
    return std::string("--system has no effect with --raw");
  }
  if (out.no_cache && out.backend == accelerators::BackendChoice::Metal) {
    return std::string("--no-cache runs on the CPU only");
  }
  if (out.no_cache && out.weights != models::WeightType::Auto &&
      out.weights != models::WeightType::F32) {
    return std::string("--no-cache runs with f32 weights only");
  }
  return std::nullopt;
}

}  // namespace forge::cli
