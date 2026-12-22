#pragma once

#include <cstddef>
#include <expected>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace vx {

    /// A failure with a stable code (`"target.unavailable"`) and a message for a person. The code is what callers and
    /// tests match on; the message may change.
    class Error : public std::runtime_error {
      public:
        Error(std::string_view code, const std::string& message)
            : std::runtime_error(std::string(code) + ": " + message), code_(code) {}

        [[nodiscard]] std::string_view code() const noexcept { return code_; }

      private:
        std::string code_;
    };

    template<class T>
    using Result = std::expected<T, Error>;

    namespace errors {
        /// The `index` of `throw_invalid` when the rule is not about one element.
        inline constexpr std::size_t k_no_index = static_cast<std::size_t>(-1);

        /// Throws `vx::Error` `array.size_mismatch`: `function` was given a span of `got` elements where it needed
        /// `expected`. Out of line (src/error.cpp, built for the baseline target), so that no copy of it is compiled
        /// with wide flags.
        [[noreturn]] void throw_size_mismatch(const char* function, std::size_t expected, std::size_t got);
        /// Throws `vx::Error` `array.empty`: `function` needs at least one element.
        [[noreturn]] void throw_empty(const char* function);
        /// Throws `vx::Error` `math.singular`: `function` met a pivot in row `row` that is zero, not finite, or lost to
        /// cancellation.
        [[noreturn]] void throw_singular(const char* function, std::size_t row);
        /// Throws `vx::Error` `argument.invalid`: an argument of `function` breaks the rule `what` states (a sentence
        /// such as "the knots must be strictly increasing"), at element `index` when one is given.
        [[noreturn]] void throw_invalid(const char* function, const char* what, std::size_t index = k_no_index);
    } // namespace errors

} // namespace vx
