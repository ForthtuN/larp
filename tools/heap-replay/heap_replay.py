"""Validate recorded allocator state and run explicit counterfactual models."""
import argparse
from bisect import bisect_left
from dataclasses import dataclass, field
import heapq
import gzip
import itertools
import json
from pathlib import Path
import statistics
import struct
import sys

MIB = 1 << 20
HEAP = 128 * MIB
STEP = 64 << 10
UPLOAD = 1
MAX_U64 = (1 << 64) - 1
FIELDS = ("s", "t_ns", "thread", "event", "a", "b", "c", "d", "e")
SOURCES = set(range(1, 14))
SOURCE_NAMES = ("unattributed", "texture_logical", "texture_arena", "texture_own",
                "texture_ahead", "heapfeed_logical", "staging_arena", "staging_own",
                "physical", "precreate", "tiles", "host_list_upload",
                "scratch_spill", "host_upload")

# V3.1 wire codes are append-only and match heap_trace.rs's repr(u8).
BINARY_MAGIC = b"LARPH31\0"
BINARY_HEADER = struct.Struct("<8s8Q")
BINARY_RECORD = struct.Struct("<QIB3x5Q")
BINARY_EVENTS = (
    "heap_install", "heap_remove", "alloc", "free", "probe", "driver_begin",
    "driver_end", "demand_start", "demand_end", "fence", "arena_install",
    "arena_cut", "arena_taken", "arena_reset", "arena_remove", "ram", "refused",
    "source_wait", "logical_cut", "logical_cut_end", "arena_activate",
    "reserve_begin", "reserve_end", "reserve_limit",
)
BINARY_PHYSICAL = {"heap_install", "heap_remove", "alloc", "free", "probe", "refused"}
BINARY_SNAPSHOT_LIMIT = 131_072
BINARY_SEGMENT_LIMIT = 262_144


class InvalidTrace(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidTrace(message)


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def events(lines, partial_tail=None):
    """Sequence is authoritative; timestamps sampled on different threads may invert."""
    expected = 0
    terminal = False
    seen_checkpoint = False
    for line_number, line in enumerate(lines, 1):
        try:
            require(not terminal, "data follows terminal trace_end")
            try:
                row = json.loads(line, object_pairs_hook=strict_object)
            except json.JSONDecodeError as exc:
                # Only a final unterminated writer fragment is recoverable.
                # Bad complete lines and schema errors always remain fatal.
                if (partial_tail is not None and seen_checkpoint
                        and not line.endswith(("\n", "\r"))
                        and line.lstrip().startswith("{")
                        and (exc.pos >= len(line.rstrip()) - 1
                             or exc.msg.startswith("Unterminated string"))):
                    partial_tail.append(line_number)
                    return
                raise
            require(isinstance(row, dict) and set(row) == set(FIELDS), "wrong fields")
            for key in FIELDS:
                if key != "event":
                    require(type(row[key]) is int and 0 <= row[key] <= MAX_U64,
                            f"{key} must be u64")
            require(isinstance(row["event"], str), "event must be a string")
            require(row["s"] == expected, f"expected sequence {expected}, got {row['s']}")
            # Writer markers are out of band: the next real record reuses s.
            if row["event"] not in ("checkpoint", "trace_end"):
                expected += 1
            terminal = row["event"] == "trace_end"
            seen_checkpoint |= row["event"] == "checkpoint"
            yield tuple(row[k] for k in FIELDS)
        except (ValueError, TypeError) as exc:
            raise InvalidTrace(f"line {line_number}: {exc}") from exc


@dataclass
class Ranges:
    capacity: int
    # Ordered half-open occupied intervals. Endpoints are physical bytes.
    occupied: list = field(default_factory=list)

    def cut(self, offset, size):
        end = offset + size
        require(size > 0 and end <= self.capacity, "cut outside capacity")
        i = bisect_left(self.occupied, (offset,))
        require(i == 0 or self.occupied[i - 1][1] <= offset, "overlapping cut")
        require(i == len(self.occupied) or end <= self.occupied[i][0], "overlapping cut")
        self.occupied.insert(i, (offset, end))

    def put(self, offset, size):
        i = bisect_left(self.occupied, (offset,))
        require(i < len(self.occupied) and self.occupied[i] == (offset, offset + size),
                "return does not match a live cut")
        self.occupied.pop(i)

    def holes(self):
        cursor = 0
        for start, end in self.occupied:
            if cursor < start:
                yield cursor, start
            cursor = end
        if cursor < self.capacity:
            yield cursor, self.capacity

    def fit(self, size, best=False):
        candidates = [(end - start, start) for start, end in self.holes()
                      if end - start >= size]
        if not candidates:
            return None
        return min(candidates)[1] if best else candidates[0][1]

    def fits_at(self, offset, size):
        return any(start <= offset and offset + size <= end for start, end in self.holes())

    def free_bytes(self):
        return self.capacity - sum(end - start for start, end in self.occupied)


@dataclass
class Demand:
    start: int
    thread: int
    size: int
    source: int
    parent: int
    flags: int
    probes: list = field(default_factory=list)
    cuts: list = field(default_factory=list)
    end: int = None
    success: bool = None
    raw_start: int = 0
    raw_end: int = None
    arena_cuts: int = 0
    arena_bytes: int = 0
    arena_installs: int = 0
    driver_calls: int = 0


@dataclass
class Cut:
    heap_id: int
    offset: int
    size: int
    time: int
    demand: int
    freed: int = None


@dataclass
class Arena:
    ranges: Ranges
    source: int
    fence: int = 0
    waiting: int = 0
    standby: bool = False
    origin: int = 0


class Trace:
    def __init__(self):
        self.heaps = {}
        self.arenas = {}
        self.seen_arenas = set()
        self.cuts = {}
        self.upload_cuts = []
        self.demands = {}
        self.logical_cuts = {}
        self.logical_cut_ends = {}
        self.active = {}
        self.pending_probe = {}
        self.drivers = {}
        self.seen_drivers = set()
        self.driver_times = []
        self.fences = {}
        self.thread_fences = {}
        self.events = 0
        self.last_time = 0
        self.model_time = -1
        self.max_timestamp_adjustment = 0
        self.start_time = None
        self.inversions = 0
        self.seal = None
        self.checkpoint_count = 0
        self.seal_time = None
        self.best_fit = False
        self.config = 0
        self.refused = set()
        self.ram_samples = 0
        self.unknown_ram_samples = 0
        self.source_waits = {}
        self.prefix_selection = None
        self.reserve_active = False
        self.reserve_published = False
        self.reserve_limit = None
        self.reserve_begins = 0
        self.reserve_ends = 0
        self.reserve_installs = 0
        self.reserve_peak_empty_plus_reserved = 0
        self.reserve_limit_samples = 0
        self.arena_activations = 0
        self.unattributed_allocs = 0
        self.unattributed_alloc_bytes = 0
        self.upload_installs = 0
        self.upload_capacities = set()
        self.upload_removes = 0
        self.upload_misses = 0
        self.upload_refusals = 0
        self.upload_bytes = 0
        self.upload_peak = 0
        self.upload_driver_failed = 0
        self.upload_driver_mandatory = 0
        self.upload_driver_optional = 0
        self.unlinked_upload_probes = 0

    def demand(self, ident):
        require(ident in self.demands and self.demands[ident].end is None,
                f"demand {ident} is not active")
        return self.demands[ident]

    def current(self, thread):
        stack = self.active.get(thread, [])
        return stack[-1] if stack else 0

    def upload_empties(self):
        return sum(not h.occupied for ident, h in self.heaps.items()
                   if ident >> 32 == UPLOAD)

    def process(self, row):
        seq, time, thread, event, a, b, c, d, e = row
        require(self.seal != "trace_end", "events after terminal boundary")
        # A writer checkpoint timestamp is not an allocator-event timestamp.
        if event not in ("checkpoint", "trace_end"):
            self.seal = None
            if time < self.last_time:
                self.inversions += 1
            self.last_time = max(time, self.last_time)
            self.model_time = max(time, self.model_time + 1)
            self.max_timestamp_adjustment = max(self.max_timestamp_adjustment, self.model_time - time)
        self.events += 1
        if seq == 0:
            require(event == "trace_start" and (a, b, c) == (1, 0, 0) and d in (0, 1),
                    "requires schema-v1 empty-start trace")
            require(time == 0 and thread == 0, "invalid header timestamp/thread")
            self.best_fit = bool(d)
            self.config = e
            self.start_time = time
            return
        require(event != "trace_start", "duplicate trace_start")
        if event in ("checkpoint", "trace_end"):
            require((a, b, c, d, e) == (0, 0, 1, 0, 0),
                    "trace is lost, overflowed or unsealed")
            require(thread == 0, "invalid writer marker thread")
            self.seal = event
            self.seal_time = time
            self.checkpoint_count += event == "checkpoint"
        elif event == "heap_install":
            require(a not in self.heaps and c < 4 and a >> 32 == c and b > 0
                    and d in (0, 1) and e == 0, "invalid heap install")
            if c == UPLOAD and d and self.reserve_active:
                require(not self.reserve_published, "duplicate reserved heap publication")
                require(self.upload_empties() < self.reserve_limit,
                        "reserved heap installation exceeds current policy cap")
                self.reserve_published = True
            self.heaps[a] = Ranges(b)
            if c == UPLOAD:
                self.upload_capacities.add(b)
                self.upload_installs += 1
                self.upload_bytes += b
                self.upload_peak = max(self.upload_peak, self.upload_bytes)
        elif event == "heap_remove":
            require(a in self.heaps and a >> 32 == b and not self.heaps[a].occupied,
                    "remove unknown/nonempty heap")
            if b == UPLOAD:
                self.upload_removes += 1
                self.upload_bytes -= self.heaps[a].capacity
            del self.heaps[a]
        elif event == "alloc":
            require(a in self.heaps and c > 0 and e in (0, 1), "invalid heap allocation")
            require(b % STEP == 0 and c % STEP == 0, "unaligned heap cut")
            require(e == 0 or (b == 0 and not self.heaps[a].occupied),
                    "new-heap cut must start at zero on an empty heap")
            if thread in self.pending_probe:
                require(self.pending_probe.pop(thread) == (a, b, c),
                        "allocation differs from recorded fit")
            self.heaps[a].cut(b, c)
            cut = Cut(a, b, c, self.model_time, d)
            self.cuts[a, b] = cut
            if d:
                self.demand(d).cuts.append(cut)
                require(self.current(thread) == d, "allocation demand is not current")
            else:
                self.unattributed_allocs += 1
                self.unattributed_alloc_bytes += c
            if a >> 32 == UPLOAD:
                self.upload_cuts.append(cut)
        elif event == "free":
            require(a in self.heaps, "free on unknown heap")
            self.heaps[a].put(b, c)
            cut = self.cuts.pop((a, b))
            # Sequence, not clock order, establishes the physical lifetime.
            cut.freed = self.model_time
        elif event == "probe":
            require(a < 4 and b > 0 and c in (0, 1, 2), "invalid probe")
            require(b % STEP == 0 and thread not in self.pending_probe,
                    "unaligned probe or previous fit not allocated")
            candidates = [(h.free_bytes(), ident, at)
                          for ident, h in self.heaps.items() if ident >> 32 == a
                          if (at := h.fit(b, self.best_fit)) is not None]
            expected = min(candidates) if candidates else None
            if c == 1:
                require(expected is not None and expected[1:] == (d, e),
                        "baseline mismatch: recorded fit differs from fullest-fit")
                self.pending_probe[thread] = (d, e, b)
            else:
                require(expected is None, "baseline mismatch: miss/refusal with a fit")
                require((c == 2) == (a in self.refused), "baseline mismatch: refusal latch")
                if a == UPLOAD:
                    self.upload_misses += c == 0
                    self.upload_refusals += c == 2
            ident = self.current(thread)
            if ident:
                self.demand(ident).probes.append((a, b, c))
            elif a == UPLOAD:
                self.unlinked_upload_probes += 1
        elif event == "driver_begin":
            require(a not in self.seen_drivers and b < 4 and c > 0 and d in (0, 1),
                    "invalid or duplicate driver begin")
            self.seen_drivers.add(a)
            if e:
                self.demand(e).driver_calls += 1
            self.drivers[a] = (time, b, c, d)
        elif event == "driver_end":
            require(a in self.drivers and self.drivers[a][1:] == (b, c, d)
                    and e in (0, 1), "driver end does not match begin")
            started, _, _, _ = self.drivers.pop(a)
            if b == UPLOAD:
                self.upload_driver_failed += e == 0
                self.upload_driver_mandatory += d == 0
                self.upload_driver_optional += d == 1
                if e and not d and time >= started:
                    self.driver_times.append(time - started)
        elif event == "demand_start":
            require(a != 0 and a not in self.demands and c in SOURCES,
                    "invalid or repeated demand")
            require(d == self.current(thread), "parent does not match current demand")
            if c in (8, 10):
                require(e & ~0x103 == 0 and b > 0 and b <= 32 * MIB and b % STEP == 0,
                        "invalid physical request flags/size")
            self.demands[a] = Demand(self.model_time, thread, b, c, d, e,
                                     raw_start=time)
            self.active.setdefault(thread, []).append(a)
        elif event == "demand_end":
            demand = self.demand(a)
            require(b in (0, 1) and c == demand.source and thread == demand.thread
                    and self.current(thread) == a, "demand end does not match current demand")
            require(thread not in self.pending_probe, "demand ends with unmatched fit")
            demand.end = self.model_time
            require(time >= demand.raw_start, "same-thread demand timestamp reversed")
            demand.raw_end = time
            demand.success = bool(b)
            self.active[thread].pop()
        elif event == "fence":
            require(a > 0, "invalid fence domain")
            # A different staging lock may publish an older sample later.
            self.fences[a] = max(b, self.fences.get(a, 0))
            self.thread_fences[thread, a] = b
        elif event == "arena_install":
            require(a not in self.seen_arenas and b > 0 and c in SOURCES and d in (0, 1),
                    "invalid arena install")
            self.seen_arenas.add(a)
            if e:
                require(e in self.demands, "unknown arena origin demand")
                self.demands[e].arena_installs += 1
            self.arenas[a] = Arena(Ranges(b), c, standby=c == 4 and bool(d),
                                   origin=e)
        elif event == "arena_activate":
            require(a in self.arenas and b == 4 and (c, d, e) == (0, 0, 0),
                    "invalid arena activation")
            arena = self.arenas[a]
            require(arena.source == 4 and arena.standby,
                    "activation requires a source-4 standby arena")
            arena.standby = False
            self.arena_activations += 1
        elif event == "arena_cut":
            require(a in self.arenas and self.arenas[a].source == e,
                    "cut on unknown/wrong arena")
            arena = self.arenas[a]
            require(not arena.standby, "standby arena cut before activation")
            require(b == (arena.ranges.occupied[-1][1] if arena.ranges.occupied else 0),
                    "arena cut is not at the current bump offset")
            arena.ranges.cut(b, c)
            if arena.source == 6:
                arena.waiting += 1
            if d:
                demand = self.demand(d)
                require(self.current(thread) == d, "arena cut demand is not current")
                demand.arena_cuts += 1
                demand.arena_bytes += c
        elif event == "arena_taken":
            require(a in self.arenas and b == 1, "take on unknown arena")
            arena = self.arenas[a]
            require(arena.source == 6 and arena.waiting > 0, "arena taken without queued piece")
            arena.waiting -= 1
            arena.fence = max(c, arena.fence)
        elif event == "arena_reset":
            require(a in self.arenas and c == 1, "reset on unknown arena")
            arena = self.arenas[a]
            require(arena.source == 6 and arena.waiting == 0 and b >= arena.fence
                    and self.thread_fences.get((thread, c), -1) == b,
                    "arena reset before completed fence or queued pieces")
            arena.ranges.occupied.clear()
        elif event == "arena_remove":
            require(a in self.arenas and b == self.arenas[a].source,
                    "remove unknown/wrong arena")
            arena = self.arenas[a]
            # A texture arena is detached as current, not destroyed. Staging
            # trim may discard submitted pieces without an intermediate reset.
            if arena.source == 6:
                require(arena.waiting == 0 and self.thread_fences.get((thread, 1), -1) >= arena.fence,
                        "remove staging arena before completed fence or queued pieces")
            del self.arenas[a]
        elif event == "ram":
            self.ram_samples += 1
            self.unknown_ram_samples += a == MAX_U64
        elif event == "reserve_begin":
            require(a == UPLOAD and b == 1 and c in (1, 2) and (d, e) == (0, 0),
                    "invalid reserve_begin")
            require(not self.reserve_active, "duplicate active reservation")
            require(self.upload_empties() < c, "reservation exceeds current policy cap")
            require(self.reserve_limit is None or self.reserve_limit == c,
                    "reserve_begin differs from last policy limit")
            self.reserve_active = True
            self.reserve_published = False
            self.reserve_limit = c
            self.reserve_begins += 1
        elif event == "reserve_end":
            require(a == UPLOAD and b in (0, 1) and (c, d, e) == (0, 0, 0),
                    "invalid reserve_end")
            require(self.reserve_active, "reserve_end without active reservation")
            require(bool(b) == self.reserve_published, "reservation outcome differs from publication")
            self.reserve_active = False
            self.reserve_published = False
            self.reserve_ends += 1
            self.reserve_installs += b
        elif event == "reserve_limit":
            require(a == UPLOAD and b in (1, 2) and c in (0, 1) and e == 0,
                    "invalid reserve_limit")
            require(bool(c) == self.reserve_active, "reservation state differs from limit sample")
            self.reserve_limit = b
            self.reserve_limit_samples += 1
        elif event == "refused":
            require(a < 4, "invalid refused kind")
            self.refused.add(a)
        elif event == "source_wait":
            if a:
                require(a in self.demands, "wait on unknown demand")
                attributed = self.demands[a]
                while attributed.source == 8 and attributed.parent:
                    attributed = self.demands[attributed.parent]
                require(b == attributed.source, "wait source differs from attribution")
            else:
                require(b == 0, "source without demand")
            self.source_waits[b] = self.source_waits.get(b, 0) + c
        elif event == "logical_cut":
            parent = self.demand(a)
            require(parent.source == 5 and b != 0 and b not in self.logical_cuts
                    and d > 0 and c + d <= MAX_U64 and e in (6, 7),
                    "invalid or repeated heapfeed logical cut")
            self.logical_cuts[b] = (a, c, d, e)
        elif event == "logical_cut_end":
            require(a in self.logical_cuts and a not in self.logical_cut_ends
                    and b in (0, 1) and (c, d, e) == (0, 0, 0),
                    "unknown or repeated heapfeed logical cut end")
            self.logical_cut_ends[a] = bool(b)
        else:
            raise InvalidTrace(f"unknown event {event!r}")
        if event in ("heap_install", "heap_remove", "alloc", "free",
                     "reserve_begin", "reserve_end", "reserve_limit"):
            empties = self.upload_empties()
            self.reserve_peak_empty_plus_reserved = max(
                self.reserve_peak_empty_plus_reserved,
                empties + int(self.reserve_active and not self.reserve_published))

    def source_report(self):
        groups = {}
        # Direct metrics and inclusive attribution are separate; ancestors
        # overlap by design and cannot be summed across sources.
        for ident, demand in self.demands.items():
            group = groups.setdefault(demand.source, {
                "started": 0, "succeeded": 0, "failed": 0, "open": 0,
                "bytes_requested": 0, "bytes_succeeded": 0, "durations": [],
                "direct_allocs": 0, "direct_alloc_bytes": 0,
                "inclusive_allocs": 0, "inclusive_alloc_bytes": 0,
                "direct_arena_cuts": 0, "direct_arena_cut_bytes": 0,
                "origin_arena_installs": 0, "parent_driver_calls": 0,
            })
            group["started"] += 1
            group["bytes_requested"] += demand.size
            if demand.raw_end is None:
                group["open"] += 1
            else:
                group["durations"].append(demand.raw_end - demand.raw_start)
                group["succeeded" if demand.success else "failed"] += 1
                if demand.success:
                    group["bytes_succeeded"] += demand.size
            group["direct_allocs"] += len(demand.cuts)
            group["direct_alloc_bytes"] += sum(cut.size for cut in demand.cuts)
            group["direct_arena_cuts"] += demand.arena_cuts
            group["direct_arena_cut_bytes"] += demand.arena_bytes
            group["origin_arena_installs"] += demand.arena_installs
            group["parent_driver_calls"] += demand.driver_calls
        for demand in self.demands.values():
            count = len(demand.cuts)
            if not count:
                continue
            size = sum(cut.size for cut in demand.cuts)
            current = demand
            while current is not None:
                groups[current.source]["inclusive_allocs"] += count
                groups[current.source]["inclusive_alloc_bytes"] += size
                current = self.demands.get(current.parent)
        result = {}
        for source, group in sorted(groups.items()):
            ordered = sorted(group.pop("durations"))
            n = len(ordered)
            group["completed"] = n
            group["inclusive_duration_ns"] = sum(ordered)
            group["max_duration_ns"] = ordered[-1] if n else None
            for name, numerator in (("p95", 950), ("p99", 990), ("p999", 999)):
                group[name + "_duration_ns"] = (
                    ordered[(numerator * n - 1) // 1000] if n else None)
            result[SOURCE_NAMES[source]] = group
        return result

    def physical_report(self):
        require(self.seal is not None, "missing sealed checkpoint/trace_end")
        return {
            "status": "recorded physical prefix valid",
            "seal": self.seal,
            "checkpoints": self.checkpoint_count,
            "writer_seal_time_ns": self.seal_time,
            "last_allocator_event_ns": self.last_time,
            "header_best_fit": self.best_fit,
            "header_config_bits": self.config,
            "events_including_boundary": self.events,
            "timestamp_inversions": self.inversions,
            "max_model_timestamp_adjustment_ns": self.max_timestamp_adjustment,
            "open_demands": sum(d.end is None for d in self.demands.values()),
            "open_driver_operations": len(self.drivers),
            "open_probe_alloc_pairs": len(self.pending_probe),
            "ram_samples": self.ram_samples,
            "unknown_ram_samples": self.unknown_ram_samples,
            "source_wait_ns": self.source_waits,
            "prefix_selection": self.prefix_selection,
            "sources": self.source_report(),
            "unattributed_allocs": self.unattributed_allocs,
            "unattributed_alloc_bytes": self.unattributed_alloc_bytes,
            "arena_activations": self.arena_activations,
            "upload_reservations": {
                "begins": self.reserve_begins, "ends": self.reserve_ends,
                "installed": self.reserve_installs, "released": self.reserve_ends - self.reserve_installs,
                "active_at_seal": self.reserve_active,
                "published_at_seal": self.reserve_published,
                "last_limit": self.reserve_limit, "limit_samples": self.reserve_limit_samples,
                "peak_empty_plus_reserved_observed": self.reserve_peak_empty_plus_reserved,
            },
            "heapfeed_logical_cuts": {
                "started": len(self.logical_cuts),
                "succeeded": sum(self.logical_cut_ends.values()),
                "cancelled_or_failed": sum(not ok for ok in self.logical_cut_ends.values()),
                "cancelled_cut_ids": sorted(ident for ident, ok in self.logical_cut_ends.items() if not ok),
                "open": len(self.logical_cuts) - len(self.logical_cut_ends),
                "bytes_requested": sum(cut[2] for cut in self.logical_cuts.values()),
            },
            "live_heap_cuts": len(self.cuts),
            "live_arena_cuts": sum(len(a.ranges.occupied) for a in self.arenas.values()),
            "upload": {
                "installs": self.upload_installs, "removes": self.upload_removes,
                "peak_installed_bytes": self.upload_peak,
                "probe_misses": self.upload_misses, "probe_refusals": self.upload_refusals,
                "mandatory_driver_calls_completed": self.upload_driver_mandatory,
                "optional_driver_calls_completed": self.upload_driver_optional,
                "driver_failures": self.upload_driver_failed,
            },
        }


def read_trace(lines):
    trace = Trace()
    for row in events(lines):
        try:
            trace.process(row)
        except InvalidTrace as exc:
            raise InvalidTrace(f"sequence {row[0]} ({row[3]}): {exc}") from exc
    require(trace.seal is not None, "missing sealed checkpoint/trace_end")
    return trace


def read_sealed_prefix(file):
    """Scan every complete record, including discarded tail, before selecting.

    A second pass reconstructs the sealed state only when a valid tail exists.
    No large copy of the input or allocator state is required.
    """
    trace = Trace()
    partial_tail = []
    selected_lines = scanned_lines = 0
    for row in events(file, partial_tail):
        scanned_lines += 1
        try:
            trace.process(row)
        except InvalidTrace as exc:
            raise InvalidTrace(f"sequence {row[0]} ({row[3]}): {exc}") from exc
        if trace.seal is not None:
            selected_lines = scanned_lines
    require(selected_lines > 0, "missing sealed checkpoint/trace_end")
    if selected_lines != scanned_lines:
        # Drop the unsealed state before reconstructing the selected prefix.
        del trace
        file.seek(0)
        trace = read_trace(itertools.islice(file, selected_lines))
    trace.prefix_selection = {
        "mode": "last sealed prefix",
        "selected_lines": selected_lines,
        "discarded_complete_lines": scanned_lines - selected_lines,
        "discarded_partial_last_line": bool(partial_tail),
        "full_session_claim": False,
    }
    return trace


def binary_row(file):
    raw = file.read(BINARY_RECORD.size)
    if not raw:
        return None
    require(len(raw) == BINARY_RECORD.size, "partial binary record")
    require(raw[13:16] == b"\0\0\0", "nonzero binary record padding")
    time, thread, code, *args = BINARY_RECORD.unpack(raw)
    require(code < len(BINARY_EVENTS) or code == 255, "unknown binary event code")
    event = "trace_end" if code == 255 else BINARY_EVENTS[code]
    return (time, thread, event, *args)


def read_binary_segment(file, physical_only=False):
    """Validate a sealed V3.1 segment. Late snapshots seed physical state only.

    The producer sequence is absolute; a segment may be separated from any
    other retained segment by intentionally discarded history. Initial
    snapshots are reconstructed by the live writer, not independently proven
    by the reader. Never simulate from an empty state at a later boundary.
    """
    raw = file.read(BINARY_HEADER.size)
    require(len(raw) == BINARY_HEADER.size, "partial binary header")
    magic, first, snapshot_count, best, config, trigger_next, trigger_ns, trigger_code, trigger_source = BINARY_HEADER.unpack(raw)
    require(magic == BINARY_MAGIC and best in (0, 1)
            and snapshot_count <= BINARY_SNAPSHOT_LIMIT,
            "invalid binary header")
    require(first != 0 or snapshot_count == 0, "initial segment has nonempty snapshot")
    if trigger_next:
        require(first < trigger_next <= first + BINARY_SEGMENT_LIMIT
                and trigger_ns >= 25_000_000 and trigger_code in (6, 8, 17),
                "invalid binary spike metadata")
    else:
        require((trigger_ns, trigger_code, trigger_source) == (0, 0, 0),
                "unexpected binary spike metadata")
    trace = Trace()
    trace.process((0, 0, 0, "trace_start", 1, 0, 0, best, config))
    for i in range(snapshot_count):
        row = binary_row(file)
        require(row is not None, "truncated physical snapshot")
        time, thread, event, a, b, c, d, e = row
        require(time == 0 and event in {"heap_install", "alloc", "probe", "refused"},
                "invalid physical snapshot record")
        if event == "probe":
            require(thread != 0 and c == 1, "snapshot probe is not a pending fit")
        else:
            require(thread == 0 and d == e == 0, "invalid snapshot state fields")
        trace.process((i + 1, *row))

    baseline = {
        "heaps": len(trace.heaps), "live_cuts": len(trace.cuts),
        "installed_upload_bytes": trace.upload_bytes,
        "pending_fit_pairs": len(trace.pending_probe),
        "refused_kinds": sorted(trace.refused),
    }
    initial_installs = trace.upload_installs
    count = 0
    physical_count = 0
    allocations = frees = 0
    first_time = last_time = None
    spike_hits = []
    starts = {}
    trigger_seen = False
    while True:
        row = binary_row(file)
        require(row is not None, "missing binary segment seal")
        time, thread, event, a, b, c, d, e = row
        if event == "trace_end":
            require((a, b, c, d, e) == (0, 0, 1, first + count, 0) and thread == 0,
                    "binary segment lost, overflowed or sequence mismatch")
            require(file.read(1) == b"", "data follows binary segment seal")
            require(not trigger_next or trigger_seen, "missing spike trigger event")
            trace.process((snapshot_count + count + 1, time, 0, event, 0, 0, 1, 0, 0))
            break
        require(count < BINARY_SEGMENT_LIMIT, "binary segment exceeds record cap")
        seq = first + count
        count += 1
        if seq + 1 == trigger_next:
            require(event == BINARY_EVENTS[trigger_code]
                    and trigger_source == (c if event == "demand_end" else b),
                    "spike metadata differs from trigger event")
            if event == "source_wait":
                require(trigger_ns == c, "spike wait duration mismatch")
            elif a in starts:
                require(trigger_ns == max(0, time - starts[a][0]),
                        "spike scope duration mismatch")
            trigger_seen = True
        first_time = time if first_time is None else min(first_time, time)
        last_time = time if last_time is None else max(last_time, time)
        if event in ("demand_start", "driver_begin"):
            starts[a] = (time, event, c if event == "demand_start" else b)
        elif event in ("demand_end", "driver_end") and a in starts:
            began, kind, source = starts.pop(a)
            if time - began >= 25_000_000:
                spike_hits.append({"sequence": seq, "kind": kind, "source_or_heap_kind": source,
                                   "elapsed_ns": time - began})
        elif event == "source_wait" and c >= 25_000_000:
            spike_hits.append({"sequence": seq, "kind": event, "source_or_heap_kind": b,
                               "elapsed_ns": c})
        if event in BINARY_PHYSICAL:
            physical_count += 1
            allocations += event == "alloc"
            frees += event == "free"
        if first == 0:
            trace.process((count, *row))
        elif event in BINARY_PHYSICAL:
            # Logical scopes, arena origins and reservations may span segments.
            # Do not validate or report them as if their earlier history existed.
            if event == "alloc":
                row = (time, thread, event, a, b, c, 0, e)
            elif event == "heap_install":
                row = (time, thread, event, a, b, c, 0, e)
            trace.process((snapshot_count + count, *row))

    segment = {
        "format": "V3.1 binary segment",
        "first_producer_sequence": first,
        "next_producer_sequence": first + count,
        "raw_events": count,
        "first_event_ns": first_time,
        "last_event_ns": last_time,
        "full_session_claim": False,
        "baseline": baseline,
        "baseline_origin": "empty start" if first == 0 else "writer-maintained physical snapshot",
        "spikes_visible_within_segment": sorted(spike_hits, key=lambda x: -x["elapsed_ns"])[:32],
        "spike_count_visible_within_segment": len(spike_hits),
        "spike_caveat": "Cross-boundary demand/driver starts may be absent from this segment.",
        "writer_trigger": ({
            "sequence": trigger_next - 1,
            "event": BINARY_EVENTS[trigger_code],
            "elapsed_ns": trigger_ns,
            "source_or_heap_kind": trigger_source,
            "pre_trigger_records": trigger_next - 1 - first,
            "post_trigger_records": first + count - trigger_next,
        } if trigger_next else None),
    }
    if first == 0:
        output = {"physical": trace.physical_report()} if physical_only else report(trace)
    else:
        output = {
            "physical": {
                "status": "physical heap transitions valid relative to writer snapshot",
                "validated_physical_events": physical_count,
                "allocation_events": allocations,
                "free_events": frees,
                "live_heap_cuts_at_seal": len(trace.cuts),
                "live_heaps_at_seal": len(trace.heaps),
                "open_probe_alloc_pairs": len(trace.pending_probe),
                "upload": {
                    "installs_in_segment": trace.upload_installs - initial_installs,
                    "removes_in_segment": trace.upload_removes,
                    "installed_bytes_at_seal": trace.upload_bytes,
                    "peak_installed_bytes_including_baseline": trace.upload_peak,
                    "probe_misses": trace.upload_misses,
                    "probe_refusals": trace.upload_refusals,
                },
                "unvalidated": ["logical scopes and links", "arena lifetimes and fences",
                                "reservation state", "driver lifecycle", "snapshot prehistory"],
            },
            "logical_model": {"status": "unavailable",
                              "reasons": ["late segment lacks full logical/arena history"],
                              "results": []},
        }
    output["segment"] = segment
    return output


@dataclass(frozen=True)
class Request:
    ident: int
    time: int
    size: int
    lifetime: int
    earliest_return: int
    grow: bool = True
    recorded_success: bool = True
    # None lifetime means live at the checkpoint; never release it in the model.


def logical_requests(trace):
    """Direct physical Upload inputs, before allocator decisions."""
    reasons = []
    requests = []
    covered = set()
    for ident, demand in trace.demands.items():
        if demand.source not in (8, 10) or (demand.flags & 3) != UPLOAD:
            continue
        if any(p[:2] != (UPLOAD, demand.size) for p in demand.probes):
            reasons.append(f"demand {ident}: mixed pools or unknown size conversion")
            continue
        grow = bool(demand.flags & 0x100)
        if demand.end is None or not demand.probes:
            reasons.append(f"demand {ident}: incomplete or missing probe")
            continue
        if not demand.success and not grow and not demand.cuts:
            # There is no observed lifetime for a hypothetical new allocation.
            # Keep the query as a read-only probe and count branch divergence.
            requests.append(Request(ident, demand.start, demand.size, None, None,
                                    grow=False, recorded_success=False))
            continue
        if not demand.success or len(demand.cuts) != 1:
            reasons.append(f"demand {ident}: failed growing or non-single-cut request")
            continue
        cut = demand.cuts[0]
        if cut.heap_id >> 32 != UPLOAD or cut.size != demand.size:
            reasons.append(f"demand {ident}: cut differs from request")
            continue
        covered.add(id(cut))
        life = None if cut.freed is None else cut.freed - cut.time
        requests.append(Request(ident, demand.start, demand.size, life, cut.freed, grow))
    if any(id(cut) not in covered for cut in trace.upload_cuts):
        reasons.append("some physical Upload cuts lack a complete linked direct request")
    if trace.unlinked_upload_probes:
        reasons.append("Upload probes are missing demand attribution")
    if trace.upload_refusals or trace.upload_driver_failed or UPLOAD in trace.refused:
        reasons.append("refusal or driver failure cannot be replayed as deterministic success")
    if trace.upload_capacities - {HEAP}:
        reasons.append("non-128-MiB Upload heap capacity")
    if any(kind == UPLOAD for _, kind, _, _ in trace.drivers.values()):
        reasons.append("Upload driver operation still open at seal")
    if any(ident >> 32 == UPLOAD for ident, _, _ in trace.pending_probe.values()):
        reasons.append("Upload probe/alloc pair still open at seal")
    if not requests:
        reasons.append("no eligible Upload requests")
    return sorted(requests, key=lambda x: x.time), reasons


@dataclass(frozen=True)
class Policy:
    singleflight: bool
    spare: str
    precreate: bool


def simulate(requests, policy, latency_ns, best_fit=False, end_ns=None):
    """Open-loop sensitivity model, independent of recorded allocator decisions."""
    require(latency_ns > 0, "model driver latency must be positive")
    queue = []
    serial = itertools.count()
    pools = {}
    pending = []
    inflight = 0
    optional = False
    peak = 0
    creates = mandatory = speculative = redundant = removed = misses = 0
    waits = []
    branch_divergences = 0
    no_grow_misses = 0
    unresolved_at_seal = 0
    now = 0
    # Equal-time release before arrival, driver completion before arrival.
    def enqueue(t, priority, event, payload):
        heapq.heappush(queue, (t, priority, next(serial), event, payload))

    def spare_limit():
        if policy.spare == "adaptive":
            return 2 if len(pending) >= 2 or inflight >= 2 else 1
        return int(policy.spare)

    def add_heap():
        nonlocal peak
        ident = 0
        while ident in pools:
            ident += 1
        pools[ident] = Ranges(HEAP)
        peak = max(peak, len(pools) * HEAP)
        return ident

    def find(size):
        choices = [(r.free_bytes(), ident, at)
                   for ident, r in pools.items()
                   if (at := r.fit(size, best_fit)) is not None]
        if not choices:
            return None
        _, ident, at = min(choices)
        return ident, at

    def trim():
        nonlocal removed
        empties = [ident for ident, r in pools.items() if not r.occupied]
        keep = max(0, spare_limit() - int(optional))
        for ident in sorted(empties)[keep:]:
            del pools[ident]
            removed += 1

    def place(req, choice):
        ident, at = choice
        pools[ident].cut(at, req.size)
        waits.append(now - req.time)
        if req.lifetime is not None:
            enqueue(max(now + req.lifetime, req.earliest_return), 0,
                    "return", (ident, at, req.size))

    def start_growth(req):
        nonlocal inflight, mandatory, creates
        inflight += 1
        mandatory += 1
        creates += 1
        enqueue(now + latency_ns, 1, "created", req)

    def dispatch():
        # Reprobe queued misses as capacity changes.
        while pending:
            if policy.singleflight and inflight:
                # The waiting request cannot recheck until the growth gate is free.
                break
            req = pending[0]
            choice = find(req.size)
            if choice is not None:
                pending.pop(0)
                place(req, choice)
            else:
                pending.pop(0)
                start_growth(req)

    def maybe_precreate():
        nonlocal optional, speculative, creates
        if not policy.precreate or optional or inflight or pending:
            return
        # Policy input is state already observed by the simulation. No lookahead.
        # Only precreate if no empty heap and the largest free hole is small.
        if any(not r.occupied for r in pools.values()):
            return
        largest = max((end - start for r in pools.values()
                       for start, end in r.holes()), default=0)
        if pools and largest < HEAP // 4 and spare_limit() > 0:
            optional = True
            speculative += 1
            creates += 1
            enqueue(now + latency_ns, 1, "optional", None)

    for req in requests:
        require(0 < req.size <= HEAP and req.size % STEP == 0, "unsupported request size")
        enqueue(req.time, 2, "request", req)
    while queue:
        now, _, _, event, payload = heapq.heappop(queue)
        if end_ns is not None and now > end_ns:
            # The input stream is sealed at a finite time. Don't claim that
            # later speculative work or returns occurred during observation.
            unresolved_at_seal = len(pending) + inflight
            break
        if event == "request":
            choice = find(payload.size)
            if not payload.recorded_success:
                # Unknown lifetime if a recorded failed probe were to succeed.
                # Leave state unchanged; report the unsupported branch.
                branch_divergences += choice is not None
                no_grow_misses += choice is None
                waits.append(0)
            elif choice is None:
                misses += 1
                if payload.grow:
                    pending.append(payload)
                    dispatch()
                else:
                    branch_divergences += 1
                    no_grow_misses += 1
                    waits.append(0)
            else:
                place(payload, choice)
        elif event == "created":
            inflight -= 1
            # Recheck on completion; a concurrent return or creation may satisfy it.
            choice = find(payload.size)
            if choice is None:
                choice = add_heap(), 0
            else:
                redundant += 1
            place(payload, choice)
            dispatch()
        elif event == "optional":
            optional = False
            if sum(not r.occupied for r in pools.values()) < spare_limit():
                add_heap()
            else:
                redundant += 1
            dispatch()
        elif event == "return":
            ident, at, size = payload
            pools[ident].put(at, size)
            dispatch()
            trim()
        if event in ("request", "created"):
            maybe_precreate()
    if end_ns is None:
        require(not pending and inflight == 0 and not optional, "model unfinished")
    ordered = sorted(waits)
    return {
        "requests_observed": len(requests), "requests_completed": len(waits),
        "requests_pending_at_seal": unresolved_at_seal,
        "optional_pending_at_seal": optional,
        "initial_misses": misses, "driver_calls": creates,
        "no_grow_misses": no_grow_misses,
        "unsupported_branch_divergences": branch_divergences,
        "mandatory_calls": mandatory, "optional_calls": speculative,
        "redundant_driver_calls": redundant, "removed_heaps": removed,
        "peak_installed_bytes": peak,
        "total_request_wait_ms": sum(waits) / 1e6,
        "p95_request_wait_ms": ordered[(95 * len(ordered) - 1) // 100] / 1e6 if waits else None,
        "max_request_wait_ms": max(waits) / 1e6 if waits else None,
    }


def report(trace):
    physical = trace.physical_report()
    requests, reasons = logical_requests(trace)
    result = {
        "physical": physical,
        "logical_model": {
            "status": "unavailable" if reasons else "approximate sensitivity model",
            "reasons": reasons,
            "scope": "linked direct Upload demands (source 8/10), not outer texture/heapfeed or arenas",
            "limitations": [
                "No exact reconstruction of V2.9 policy, no FPS or wall-clock savings estimate.",
                "Fixed arrival times; no CPU scheduling, RAM budget, resource creation or GPU timing feedback.",
                "Timestamp ties/inversions normalized by at least 1 ns to preserve recorded sequence.",
                "Return cannot precede observed free or modeled allocation plus observed lifetime; live-at-seal cuts remain live.",
                "128 MiB heaps, fullest-fit and header hole policy, instant bookkeeping, deterministic tie-breaking.",
                "Adaptive spare is an illustrative backlog rule (one or two), not the runtime implementation.",
                "Precreation uses an illustrative past-state trigger; no RAM availability input.",
                "Driver time is constant per run; measured means median successful mandatory Upload CreateHeap duration.",
                "Summed request waits overlap; cannot be added to frame time.",
                "Recorded unsuccessful existing-only probes are read-only: a hypothetical success has no known lifetime.",
                "Branch divergences invalidate direct comparisons of downstream workload; they are counted, not hidden.",
                "Metrics stop at seal; pending requests are excluded from completed-wait percentiles.",
            ],
            "results": [],
        },
    }
    if reasons:
        return result
    observed_durations = [trace.demands[r.ident].end - trace.demands[r.ident].start
                          for r in requests]
    result["logical_model"]["recorded_workload"] = {
        "direct_requests": len(requests),
        "existing_only_requests": sum(not r.grow for r in requests),
        "recorded_unsuccessful_requests": sum(not r.recorded_success for r in requests),
        "recorded_inclusive_request_duration_ms": sum(observed_durations) / 1e6,
        "recorded_successful_mandatory_driver_duration_ms":
            [t / 1e6 for t in trace.driver_times],
    }
    timings = [(f"{ms}ms", ms * 1_000_000) for ms in (10, 50, 100, 200)]
    if trace.driver_times and statistics.median(trace.driver_times) > 0:
        timings.append(("measured_median", int(statistics.median(trace.driver_times))))
    else:
        result["logical_model"]["measured_unavailable"] = "no positive successful mandatory duration"
    for label, ns in timings:
        for singleflight, spare, precreate in itertools.product(
                (False, True), ("1", "2", "adaptive"), (False, True)):
            policy = Policy(singleflight, spare, precreate)
            result["logical_model"]["results"].append({
                "latency": label, "latency_ns": ns, "singleflight": singleflight,
                "spare": spare, "precreate": precreate,
                **simulate(requests, policy, ns, trace.best_fit, trace.model_time),
            })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--physical-only", action="store_true")
    parser.add_argument("--sealed-prefix", action="store_true",
                        help="validate all complete lines, then select the last sealed prefix")
    args = parser.parse_args(argv)
    try:
        if args.trace.suffix.lower() == ".htr":
            with args.trace.open("rb") as file:
                output = read_binary_segment(file, args.physical_only)
        else:
            opener = gzip.open if args.trace.suffix.lower() == ".gz" else open
            with opener(args.trace, "rt", encoding="utf-8-sig") as file:
                trace = read_sealed_prefix(file) if args.sealed_prefix else read_trace(file)
            output = {"physical": trace.physical_report()} if args.physical_only else report(trace)
        print(json.dumps(output, indent=2, sort_keys=True))
    except (OSError, EOFError, UnicodeError, InvalidTrace) as exc:
        print(f"heap-replay: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
