#pragma once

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

        [[nodiscard]] std::string_view code() const noexcept {
            return code_;
        }

    private:
        std::string code_;
    };

    template<class T>
    using Result = std::expected<T, Error>;

} // namespace vx
