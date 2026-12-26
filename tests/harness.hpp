// Minimal test harness (no external framework).
//
//   PM_TEST(name) { CHECK(cond); CHECK_EQ(a, b); CHECK_NEAR(a, b, tol); REQUIRE(cond); }
//
// CHECK* record a failure and continue; REQUIRE aborts the current test. An exception escaping a
// test is a failure. Exactly one translation unit per executable defines PM_TEST_MAIN before
// including this header (tests/CMakeLists.txt generates it); its main() runs every registered test
// (or those whose name contains argv[1]) and returns nonzero if any failed.
#pragma once

#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#ifndef PM_SOURCE_DIR
#define PM_SOURCE_DIR "."
#endif

namespace pm::test {

struct TestCase {
    const char* name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}

inline long& failure_count() {
    static long n = 0;
    return n;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

struct RequireFailed {};

inline void report(const char* file, int line, const std::string& msg) {
    failure_count()++;
    std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, msg.c_str());
}

template <class T> std::string show(const T& v) {
    std::ostringstream o;
    if constexpr (std::is_integral_v<T> && sizeof(T) == 1) {
        o << static_cast<int>(v);
    } else if constexpr (requires { o << v; }) {
        o << v;
    } else {
        o << "<value>";
    }
    return o.str();
}

inline std::string data_path(const std::string& rel) {
    return std::string(PM_SOURCE_DIR) + "/" + rel;
}

inline int run_all(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : "";
    int failed_tests = 0, ran = 0;
    for (const auto& tc : registry()) {
        if (!filter.empty() && std::string(tc.name).find(filter) == std::string::npos) continue;
        ran++;
        const long before = failure_count();
        const auto t0 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[ RUN  ] %s\n", tc.name);
        try {
            tc.fn();
        } catch (const RequireFailed&) {
        } catch (const std::exception& e) {
            report(__FILE__, __LINE__, std::string("exception: ") + e.what());
        } catch (...) {
            report(__FILE__, __LINE__, "unknown exception");
        }
        const double secs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (failure_count() != before) {
            failed_tests++;
            std::fprintf(stderr, "[ FAIL ] %s (%.2fs)\n", tc.name, secs);
        } else {
            std::fprintf(stderr, "[  OK  ] %s (%.2fs)\n", tc.name, secs);
        }
    }
    std::fprintf(stderr, "%d test(s) run, %d failed, %ld failed check(s)\n", ran, failed_tests,
                 failure_count());
    if (ran == 0) {
        std::fprintf(stderr, "no tests matched\n");
        return 2;
    }
    return failed_tests == 0 ? 0 : 1;
}

} // namespace pm::test

#define PM_TEST_CAT2(a, b) a##b
#define PM_TEST_CAT(a, b) PM_TEST_CAT2(a, b)
#define PM_TEST(name)                                                                              \
    static void PM_TEST_CAT(pm_test_fn_, name)();                                                  \
    static ::pm::test::Registrar PM_TEST_CAT(pm_test_reg_, name)(#name,                            \
                                                                 PM_TEST_CAT(pm_test_fn_, name));  \
    static void PM_TEST_CAT(pm_test_fn_, name)()

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) ::pm::test::report(__FILE__, __LINE__, "CHECK(" #cond ")");                   \
    } while (0)

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ::pm::test::report(__FILE__, __LINE__, "REQUIRE(" #cond ")");                          \
            throw ::pm::test::RequireFailed{};                                                     \
        }                                                                                          \
    } while (0)

#define CHECK_EQ(a, b)                                                                             \
    do {                                                                                           \
        const auto pm_a_ = (a);                                                                    \
        const auto pm_b_ = (b);                                                                    \
        if (!(pm_a_ == pm_b_))                                                                     \
            ::pm::test::report(__FILE__, __LINE__,                                                 \
                               "CHECK_EQ(" #a ", " #b "): " + ::pm::test::show(pm_a_) +            \
                                   " != " + ::pm::test::show(pm_b_));                              \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                      \
    do {                                                                                           \
        const double pm_a_ = static_cast<double>(a);                                               \
        const double pm_b_ = static_cast<double>(b);                                               \
        if (!(std::fabs(pm_a_ - pm_b_) <= (tol)))                                                  \
            ::pm::test::report(__FILE__, __LINE__,                                                 \
                               "CHECK_NEAR(" #a ", " #b ", " #tol "): " +                          \
                                   ::pm::test::show(pm_a_) + " vs " + ::pm::test::show(pm_b_));    \
    } while (0)

#ifdef PM_TEST_MAIN
int main(int argc, char** argv) {
    return ::pm::test::run_all(argc, argv);
}
#endif
