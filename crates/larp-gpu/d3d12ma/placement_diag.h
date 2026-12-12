#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

// Matched by #[repr(C)] PlacementDiag in texheap.rs. All timings are
// cumulative wall microseconds per shim request, including failed attempts.
struct PlacementDiag {
    uint64_t info_us, allocate_us, pool_wait_us, heap_us, placed_us;
    uint64_t info_calls, allocate_calls, heap_calls, placed_calls;
    uint64_t heap_active_max, heap_overlap_max, placed_active_max, placed_overlap_max;
};
static_assert(sizeof(PlacementDiag) == 13 * sizeof(uint64_t), "PlacementDiag Rust ABI");

namespace placement_diag {
inline thread_local PlacementDiag* current = nullptr;
// Low 32 bits: active measured calls. High 32 bits: starts (mod 2^32).
// A single atomic order lets each call count existing and later overlapping
// calls without a lock, even if those later calls finish before it does.
inline std::atomic<uint64_t> driver_state{0};
inline constexpr uint64_t driver_enter = (uint64_t{1} << 32) + 1;

struct Request {
    PlacementDiag* previous;
    explicit Request(PlacementDiag* diag) : previous(current) { current = diag; }
    ~Request() { current = previous; }
};

class Measure {
    using Clock = std::chrono::steady_clock;
    PlacementDiag* diag;
    uint64_t PlacementDiag::*field;
    Clock::time_point start{};
    bool driver;
    uint64_t entry = 0;
public:
    explicit Measure(uint64_t PlacementDiag::*field,
                     uint64_t PlacementDiag::*calls = nullptr, bool driver = false)
        : diag(current), field(field), driver(driver) {
        if (!diag) return;
        if (calls) ++(diag->*calls);
        if (driver) {
            entry = driver_state.fetch_add(driver_enter, std::memory_order_relaxed);
            const uint64_t active = uint64_t(uint32_t(entry)) + 1;
            auto& maximum = field == &PlacementDiag::heap_us ? diag->heap_active_max : diag->placed_active_max;
            if (active > maximum) maximum = active;
        }
        start = Clock::now();
    }
    Measure(const Measure&) = delete;
    Measure& operator=(const Measure&) = delete;
    void finish() {
        if (!diag) return;
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
        if (driver) {
            const uint64_t end = driver_state.fetch_sub(1, std::memory_order_relaxed);
            const uint32_t later = uint32_t(end >> 32) - uint32_t(entry >> 32) - 1;
            const uint64_t overlaps = uint64_t(uint32_t(entry)) + later;
            auto& maximum = field == &PlacementDiag::heap_us ? diag->heap_overlap_max : diag->placed_overlap_max;
            if (overlaps > maximum) maximum = overlaps;
        }
        diag->*field += uint64_t(us);
        diag = nullptr;
    }
    ~Measure() { finish(); }
};
} // namespace placement_diag
