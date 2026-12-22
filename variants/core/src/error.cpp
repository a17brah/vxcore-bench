#include "vx/base/error.hpp"

#include <string>

namespace vx::errors {

    void throw_size_mismatch(const char* function, std::size_t expected, std::size_t got) {
        throw Error("array.size_mismatch", std::string(function) + ": a span has " + std::to_string(got) +
                                               " elements where " + std::to_string(expected) + " are needed");
    }

    void throw_empty(const char* function) {
        throw Error("array.empty", std::string(function) + ": the span is empty");
    }

    void throw_singular(const char* function, std::size_t row) {
        throw Error("math.singular", std::string(function) + ": the pivot of row " + std::to_string(row) +
                                         " is zero, not finite, or lost to cancellation");
    }

    void throw_invalid(const char* function, const char* what, std::size_t index) {
        std::string message = std::string(function) + ": " + what;
        if (index != k_no_index) {
            message += " (element " + std::to_string(index) + ")";
        }
        throw Error("argument.invalid", message);
    }

} // namespace vx::errors
