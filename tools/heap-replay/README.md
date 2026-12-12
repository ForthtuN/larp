# Heap trace validation and replay

Python 3.9+ (standard library only). From the repository root:

    python tools/heap-replay/heap_replay.py capture.jsonl > replay.json
    python tools/heap-replay/heap_replay.py capture.jsonl --physical-only
    python tools/heap-replay/heap_replay.py capture.jsonl.gz --sealed-prefix
    python tools/heap-replay/heap_replay.py capture.jsonl.initial.htr --physical-only
    python tools/heap-replay/heap_replay.py capture.jsonl.spike-0.htr
    python -m unittest discover -s tools/heap-replay -p "test_*.py"

Run tests through GitHub Actions for this project. The tool does not launch the
game, load D3D12, modify the trace, or import the runtime. An invalid trace exits
2 and writes the reason to stderr. A valid physical prefix with insufficient
logical inputs returns a JSON report with logical_model.status = unavailable
and explicit reasons, not fabricated numbers.

## V3.1 continuous, bounded recording

V3.1 trace is an independent opt-in; it supersedes V3.0 trace when both
are enabled. The existing LARP_HEAP_TRACE_PATH must name a new file.
V3.1 creates a small manifest at that path and companion binary files:

- .initial.htr: the first segment, retained permanently for empty-start replay.
- .recent-0.htr / .recent-1.htr: latest two representative segments, at most
  one saved every 60 seconds after the initial segment.
- .spike-0.htr / .spike-1.htr: latest two saved spike segments, at most one
  per 30 seconds; a spike already retained in the initial segment needs no copy.
- .loss.htr: an explicitly invalid segment when recording loses continuity.

The producer ring stays bounded at 131,072 records. The writer consumes
every published event, including events in discarded segments, into a
physical-state tracker and reusable buffers. It saves only selected
segments; gaps in the retained files are intentional. Each segment holds
at most 262,144 raw records or about five seconds of writer time, whichever
comes first. A writer-observed demand/driver duration or source wait of
at least 25 ms triggers a capture, collecting up to 65,536 subsequent
records or two seconds, subject to the segment cap. Pre/post context can
be zero at a boundary; the report gives actual record counts and timestamps.
This is a heap latency trigger, not a frame-time trigger. Shorter windows
are expected under heavy event load. The writer may skip a representative
or spike save when ring backlog is at least one quarter of capacity.
Writer-observed maximum backlog, saves and pressure-skips appear in the
heap trace progress log. Skipped captures and cooldown gaps are not recovered.

The state cap is 131,072 tracked entries including open demand/driver IDs;
exceeding it or losing producer records permanently ends continuity. Fixed
buffers hold 21 MiB of records and snapshot bytes; the producer ring is
approximately 9 MiB on x64, plus bounded map allocations and writer
overhead. Each segment is at most 21 MiB plus 128 bytes of framing. Six
file slots (including a loss or in-flight replacement file) bound normal
storage to approximately 126 MiB per capture; replacement writes use a
temporary file and then rename. This excludes small manifest/log files.
The normal maximum sustained writes are three segments per minute (~63 MiB
per minute before filesystem overhead); actual sizes can be much smaller.
There is no full-session archive, and a process exit may lose the unsaved
in-memory segment. A prior sealed file can remain valid for its own range,
even when the manifest later reports loss. It never certifies later activity.

The initial segment runs the existing full validator from an empty state.
Later segments seed physical heaps, occupied ranges, pending fit/cut pairs
and refusal latches from the writer-maintained snapshot. They validate
subsequent physical installs, removes, allocations, frees and probes.
Discarded prehistory cannot be independently checked. All raw event
types (including logical, arena, driver, fence and reservation events)
remain in retained segment files, but later snapshots do not reconstruct
their complete cross-boundary state. The reader explicitly disables full
logical replay and counterfactual simulation for those segments. Neither
the initial nor a later segment is a complete session. Do not concatenate
noncontiguous retained segments or treat seeded cuts as new allocations.

Binary format: little-endian 72-byte header (8-byte magic LARPH31 plus NUL,
then eight u64 values: first producer sequence, snapshot record count,
best-fit flag, config bits, trigger sequence plus one or zero, trigger
duration ns, trigger event code, trigger source/heap kind). Snapshot records
precede raw records. Each record is 56 bytes: u64 timestamp ns, u32 thread,
u8 event code, three zero padding bytes and five u64 arguments. Codes are
the append-only BINARY_EVENTS order in heap_replay.py. Code 255 is the
terminal marker with arguments lost, overflow, sealed=1, absolute next
producer sequence, 0. Producer sequences are implicit and contiguous within
each raw segment. The reader rejects missing/partial seals, count mismatches,
unknown codes, invalid physical state and any loss marker. No partial binary
prefix recovery is attempted. Files have no cryptographic integrity proof.

V3.1 diagnostics supersedes V3.0 diagnostics independently of trace.
Request counts, bytes, outcome counts, growth/miss/wait counters are still
counted. Timing for hot logical sources 1/5 samples every 64th request;
other sources keep exact per-request timing. CPU cycle measurements remain
sampled every 512 requests. The cumulative source log includes timing_stride
and timing_samples. For stride 64, inclusive_ns, max_ns and histogram
percentiles describe only sampled requests and are not full totals or a
guaranteed maximum; deterministic sampling can miss periodic workloads.
Compare diagnostics OFF, V3.0 ON, V3.1 ON independently of trace in CI.

## Wire format (v1)

Every JSONL object has exactly s, t_ns, thread, event, a, b, c, d, e.
All but event are unsigned 64-bit integers. Real records are contiguous,
starting with trace_start at s=0. Checkpoint and trace_end are out-of-band:
their s equals the next real sequence, so later records can reuse that s.
The input must end at one of these markers. Copy a sealed prefix; a partial
write or unsealed tail is rejected. A lost/overflowed marker anywhere rejects
the capture. A trace_end is terminal. Writer checkpoints certify prefixes,
not all activity up to their wall-clock timestamp. Open demands, driver
calls, live cuts and an interrupted probe/cut pair are reported at the seal.

Use --sealed-prefix to scan all complete JSONL records, validate them,
and select the last sealed boundary. An unsealed but valid tail is excluded
from the report. Only a recognizable unfinished JSON object on the final
unterminated line after a checkpoint can be discarded as partial; malformed
complete lines, invalid schema/state, and lost/overflow markers anywhere
remain fatal. The report gives selected/discarded line counts and explicitly
denies a full-session claim. A truncated marker cannot certify anything.
Gzip (.gz) input is supported; gzip corruption/truncation remains fatal.

| event | a | b | c | d | e |
|---|---|---|---|---|---|
| trace_start | version=1 | lost=0 | empty baseline=0 | best-fit flag | config bits |
| checkpoint / trace_end | lost | overflow | sealed=1 | 0 | 0 |
| heap_install | heap ID | capacity | kind | optional | 0 |
| heap_remove | heap ID | kind | 0 | 0 | 0 |
| alloc | heap ID | offset | size | demand ID or 0 | new heap |
| free | heap ID | offset | size | 0 | 0 |
| probe | kind | size | miss=0, fit=1, refused=2 | fit heap ID | fit offset |
| driver_begin / driver_end | operation ID | kind | size | optional | parent demand ID or 0 (begin), success (end) |
| demand_start | demand ID | size | source | parent ID | flags |
| demand_end | demand ID | success | source | 0 | 0 |
| arena_install | arena ID | capacity | source | spare | origin demand ID or 0 |
| arena_activate | arena ID | source=4 | 0 | 0 | 0 |
| arena_cut | arena ID | offset | size | demand ID or 0 | source |
| arena_taken | arena ID | pieces=1 | submission fence | 0 | 0 |
| arena_reset | arena ID | completed fence | domain=1 | 0 | 0 |
| arena_remove | arena ID | source | 0 | 0 | 0 |
| fence | domain | completed fence | 0 | 0 | 0 |
| ram | available bytes or u64::MAX | 0 | 0 | 0 | 0 |
| refused | kind | 0 | 0 | 0 | 0 |
| source_wait | demand ID | attributed source | elapsed ns | 0 | 0 |
| logical_cut | source-5 parent ID | subrequest ID | heap offset | raw size | 6 arena / 7 own |
| logical_cut_end | subrequest ID | success | 0 | 0 | 0 |
| reserve_begin | kind=1 | reserved=1 | total policy cap (1/2) | 0 | 0 |
| reserve_end | kind=1 | released=0, installed=1 | 0 | 0 | 0 |
| reserve_limit | kind=1 | total policy cap (1/2) | reserved=0/1 | RAM available or u64::MAX | 0 |

Heap ID is (kind << 32) | slot; slot IDs can be reused after removal.
Kinds are Card=0, Upload=1, ReadBack=2, Shared=3. Source IDs:

1. Texture logical
2. Texture arena
3. Texture own
4. Texture ahead
5. Heapfeed logical
6. Staging arena
7. Staging own
8. Physical placed-piece request
9. Optional precreate
10. Tiles
11. HostListUpload
12. ScratchSpill
13. HostUpload

Sources 8/10 have aligned size and flags kind | (grow_allowed << 8).
Source 9 has Upload kind in flags. Header config bits 0..3 are V3 heapfeed,
predict, adaptive, standby. IDs for scopes/arenas/driver operations are
unique; offsets and slots are not global IDs.

## What is validated

Physical transitions are processed in sequence order, including repeated
checkpoints. Each live heap range has to fit, not overlap, and be returned
exactly once before a nonempty heap could be removed. Probe results are
compared against reconstructed free ranges using fullest-fit and the header's
first/best-hole policy and stable slot order. A successful probe must match
its subsequent cut. Texture arena removal detaches it logically; it does not
prove that its backing resource was freed. Staging bump cuts cannot overlap.
A staging reset must have zero queued pieces and a completed fence at least
as large as the greatest submitted fence. A staging trim can detach submitted
pieces after completion. Fence observations can arrive out of sample order
across threads, so reset/trim uses the same thread's recorded sample.
Logical heapfeed cut IDs must be unique, with known parent and one terminal
outcome; cuts still open at the checkpoint are reported. The report does not
reconstruct logical arena allocation from these IDs. The physical report validates recorded events; it
cannot prove that instrumentation emitted every required transition or that
unrecorded resource lifetimes or GPU references were correct.

Source-4 standby activation is a separate transition from staging
arena_taken. A standby must be activated before its first cut. Arena
installation origin may already be complete, but driver parent must be an
active demand. Nonzero links must refer to known demands.
Upload reservations must begin/end in pairs, with publication matching
the installed outcome and capacity under the recorded policy at reserve
and optional installation. A limit sample may precede removal of excess
spares, so transient counts are not treated as violations. The observed
empty-plus-reserved peak excludes double-counting a reservation after its
heap is published; other install/free transitions can still show temporary
empty heaps before the next cut or removal.

The per-source report includes all started and completed demand scopes,
requested/successful bytes, inclusive raw elapsed ns and nearest-rank
p95/p99/p999 for completed scopes (including failures). Open scopes have
no completed duration. Direct physical allocations count their actual
recorded demand IDs; inclusive allocations also count all enclosing
scopes. These nested metrics overlap and must not be summed across sources.
Arena cuts/installs and parent driver calls are separate counters, not
proof of committed-resource allocation. Zero-outcome logical-cut IDs are
listed explicitly as cancelled/failed; the wire format does not distinguish
cancellation from failure.

Timestamps are sampled on multiple threads and may invert relative to the
sequence. The validator uses sequence order. For the timing model, event times
are normalized to a strictly increasing sequence, advancing an inverted or
tied time by at least 1 ns. The largest adjustment is reported. Driver
duration uses raw begin/end timestamps. Writer checkpoint time is separate.

## Counterfactual model

The report includes recorded physical metrics and an explicitly approximate
open-loop sensitivity model. It uses pre-decision physical Upload requests
(source 8/10), not the outcome of probe as an arrival. The parent texture or
heapfeed demand is not replayed as a new physical request. Actual cut/return
records provide conservative lifetimes; a simulated return cannot precede
either the actual return or the simulated placement plus observed lifetime.
Cuts still live at the seal are never freed in the model. This preserves
observed resource release constraints without inventing a GPU schedule.

Each run varies:

- Driver latency: 10, 50, 100, 200 ms, and the median measured successful
  mandatory Upload CreateHeap duration (when present).
- Mandatory growth: concurrent or singleflight with recheck.
- Spare retention: one, two, or illustrative adaptive one/two based on
  backlog/inflight growth.
- Speculative creation: off or on, with one optional creation when current
  free space has no empty heap and the largest hole is below 32 MiB.

All combinations use 128 MiB heaps, the recorded hole-selection policy,
stable slot reuse, and deterministic event ordering. Optional creation can
overlap mandatory work; completion rechecks capacity. A no-growth request
does not start a driver creation. A recorded unsuccessful existing-only
probe lacks a lifetime if it hypothetically succeeds: it remains a read-only
probe, and that divergence is counted. A recorded successful existing-only
request that would fail also counts as a divergence. Those scenarios are
sensitivity experiments, not comparable exact downstream workloads.

The model is unavailable for uncovered Upload cuts, unlinked Upload probes,
incomplete direct demands, driver failure/refusal, nonstandard capacities
or absent inputs. It does not reconstruct full V2.9/V3 policies, adaptive RAM
rules, texture arenas, heapfeed singleflight, resource creation costs,
committed fallbacks or game feedback. No claim is made about FPS, real
frame-time savings or RAM/VRAM usage. Peak installed bytes excludes driver
inflight capacity and committed allocations. Summed request wait can overlap
between threads. Completed-wait percentiles exclude pending requests; metrics
stop at the last allocator event of the sealed prefix. Use hardware A/B to
verify any proposed change.
