import json
import io
import gzip
import unittest

from heap_replay import (
    HEAP, MIB, STEP, InvalidTrace, Policy, Request, logical_requests,
    read_trace, read_sealed_prefix, report, simulate, read_binary_segment,
    BINARY_HEADER, BINARY_MAGIC, BINARY_RECORD, BINARY_EVENTS,
)

UPLOAD_HEAP = 1 << 32


def fixture(*rows):
    """Rows: event, a..e; optional timestamp/thread passed as a tuple prefix."""
    sequence = 0
    for index, row in enumerate(rows):
        if isinstance(row[0], tuple):
            time, thread = row[0]
            row = row[1:]
        else:
            time, thread = index * 1_000_000, 1
        event, *args = row
        args += [0] * (5 - len(args))
        if event in ("checkpoint", "trace_end", "trace_start"):
            thread = 0
        yield json.dumps(dict(zip(
            ("s", "t_ns", "thread", "event", "a", "b", "c", "d", "e"),
            (sequence, time, thread, event, *args),
        )))
        if event not in ("checkpoint", "trace_end"):
            sequence += 1


START = ("trace_start", 1, 0, 0, 0, 0)
SEAL = ("checkpoint", 0, 0, 1)
END = ("trace_end", 0, 0, 1)


def binary_record(event, *args, time=0, thread=1):
    code = 255 if event == "trace_end" else BINARY_EVENTS.index(event)
    return BINARY_RECORD.pack(time, thread, code, *(list(args) + [0] * (5-len(args))))


def binary_fixture(first, snapshot, records, *, trigger=(0, 0, 0, 0), lost=0, next_seq=None):
    header = BINARY_HEADER.pack(BINARY_MAGIC, first, len(snapshot), 0, 0, *trigger)
    seal = binary_record("trace_end", lost, 0, 1,
                         first + len(records) if next_seq is None else next_seq, 0, thread=0)
    return io.BytesIO(header + b"".join(snapshot + records) + seal)


class BinarySegmentTests(unittest.TestCase):
    def test_initial_segment_full_validator(self):
        rows = [binary_record("heap_install", UPLOAD_HEAP, HEAP, 1),
                binary_record("alloc", UPLOAD_HEAP, 0, STEP),
                binary_record("free", UPLOAD_HEAP, 0, STEP)]
        result = read_binary_segment(binary_fixture(0, [], rows), physical_only=True)
        self.assertEqual(result["physical"]["live_heap_cuts"], 0)
        self.assertFalse(result["segment"]["full_session_claim"])

    def test_late_segment_restores_live_ranges_and_pending_fit(self):
        seed = [binary_record("heap_install", UPLOAD_HEAP, HEAP, 1, thread=0),
                binary_record("alloc", UPLOAD_HEAP, 0, STEP, thread=0),
                binary_record("probe", 1, STEP, 1, UPLOAD_HEAP, STEP, thread=7)]
        rows = [binary_record("alloc", UPLOAD_HEAP, STEP, STEP, 99, thread=7),
                binary_record("free", UPLOAD_HEAP, 0, STEP),
                binary_record("free", UPLOAD_HEAP, STEP, STEP),
                binary_record("heap_remove", UPLOAD_HEAP, 1)]
        result = read_binary_segment(binary_fixture(100, seed, rows))
        self.assertEqual(result["segment"]["baseline"]["live_cuts"], 1)
        self.assertEqual(result["physical"]["live_heap_cuts_at_seal"], 0)
        self.assertEqual(result["physical"]["open_probe_alloc_pairs"], 0)
        self.assertEqual(result["logical_model"]["status"], "unavailable")

    def test_cross_boundary_trigger_metadata(self):
        rows = [binary_record("driver_end", 77, 1, HEAP, 0, 1, time=100_000_000)]
        result = read_binary_segment(binary_fixture(10, [], rows, trigger=(11, 50_000_000, 6, 1)))
        self.assertEqual(result["segment"]["writer_trigger"]["elapsed_ns"], 50_000_000)
        self.assertEqual(result["segment"]["writer_trigger"]["post_trigger_records"], 0)
        self.assertEqual(result["segment"]["spike_count_visible_within_segment"], 0)

    def test_fail_closed(self):
        for file in (binary_fixture(0, [], [], lost=1),
                     binary_fixture(4, [], [], next_seq=5),
                     io.BytesIO(binary_fixture(0, [], []).getvalue()[:-1]),
                     io.BytesIO(binary_fixture(0, [], []).getvalue()+b"x"),
                     binary_fixture(1, [], [binary_record("free", UPLOAD_HEAP, 0, STEP)]),
                     binary_fixture(1, [], [binary_record("source_wait", 0, 0, 30_000_000)],
                                    trigger=(2, 31_000_000, 17, 0))):
            with self.assertRaises(InvalidTrace):
                read_binary_segment(file)


def valid_rows():
    return [
        START,
        ("demand_start", 1, STEP, 8, 0, 0x101),
        ("probe", 1, STEP, 0),
        ("driver_begin", 2, 1, HEAP, 0),
        ("driver_end", 2, 1, HEAP, 0, 1),
        ("heap_install", UPLOAD_HEAP, HEAP, 1),
        ("alloc", UPLOAD_HEAP, 0, STEP, 1, 1),
        ("demand_end", 1, 1, 8),
        SEAL,
        ("demand_start", 3, STEP, 8, 0, 1),
        ("probe", 1, STEP, 1, UPLOAD_HEAP, STEP),
        ("alloc", UPLOAD_HEAP, STEP, STEP, 3),
        ("demand_end", 3, 1, 8),
        ("free", UPLOAD_HEAP, 0, STEP),
        ("free", UPLOAD_HEAP, STEP, STEP),
        ("heap_remove", UPLOAD_HEAP, 1),
        # Slot identifiers are reusable only after a removal.
        ("heap_install", UPLOAD_HEAP, HEAP, 1, 1),
        ("heap_remove", UPLOAD_HEAP, 1),
        END,
    ]


class TraceTests(unittest.TestCase):
    def assert_invalid(self, rows, message):
        with self.assertRaisesRegex(InvalidTrace, message):
            read_trace(fixture(*rows))

    def test_valid_physical_and_logical(self):
        trace = read_trace(fixture(*valid_rows()))
        self.assertEqual(trace.physical_report()["checkpoints"], 1)
        self.assertEqual(trace.physical_report()["live_heap_cuts"], 0)
        self.assertEqual(trace.physical_report()["upload"]["installs"], 2)
        requests, reasons = logical_requests(trace)
        self.assertEqual(reasons, [])
        self.assertEqual([r.grow for r in requests], [True, False])
        self.assertEqual(requests[0].lifetime, 7_000_000)
        result = report(trace)
        self.assertEqual(len(result["logical_model"]["results"]), 60)
        self.assertEqual(result, report(trace))

    def test_checkpoint_can_repeat_then_continue(self):
        rows = [START, SEAL, SEAL, ("heap_install", UPLOAD_HEAP, HEAP, 1), SEAL]
        trace = read_trace(fixture(*rows))
        self.assertEqual(trace.checkpoint_count, 3)
        self.assertEqual(trace.upload_installs, 1)

    def test_incomplete_prefix_and_loss(self):
        self.assert_invalid([START], "missing sealed")
        self.assert_invalid([START, SEAL, ("ram", 1)], "missing sealed")
        self.assert_invalid([START, ("checkpoint", 1, 0, 1)], "lost")
        self.assert_invalid([START, ("checkpoint", 0, 1, 1)], "overflowed")
        self.assert_invalid([START, ("checkpoint", 0, 0, 0)], "unsealed")
        self.assert_invalid([START, END, SEAL], "terminal")

    def test_bad_sequence_and_json(self):
        rows = list(fixture(START, ("ram", 123), END))
        bad = json.loads(rows[1])
        bad["s"] += 1
        rows[1] = json.dumps(bad)
        with self.assertRaisesRegex(InvalidTrace, "expected sequence"):
            read_trace(rows)
        with self.assertRaisesRegex(InvalidTrace, "duplicate JSON key"):
            read_trace([rows[0].replace('"s": 0', '"s": 0, "s": 0')])
        with self.assertRaisesRegex(InvalidTrace, "u64"):
            read_trace([rows[0].replace('"a": 1', '"a": true')])

    def test_physical_overlap_bad_return_and_live_removal(self):
        base = [START, ("heap_install", UPLOAD_HEAP, HEAP, 1),
                ("alloc", UPLOAD_HEAP, 0, STEP)]
        for tail, message in [
            ([("alloc", UPLOAD_HEAP, 0, STEP)], "overlapping"),
            ([("free", UPLOAD_HEAP, 0, 2 * STEP)], "live cut"),
            ([("heap_remove", UPLOAD_HEAP, 1)], "nonempty"),
            ([("alloc", UPLOAD_HEAP, HEAP, STEP)], "outside"),
        ]:
            with self.subTest(message=message):
                self.assert_invalid(base + tail + [END], message)

    def test_baseline_mismatch_even_if_alternative_is_free(self):
        base = [START, ("heap_install", UPLOAD_HEAP, HEAP, 1),
                ("heap_install", UPLOAD_HEAP + 1, HEAP, 1),
                ("alloc", UPLOAD_HEAP, 0, STEP)]
        self.assert_invalid(base + [("probe", 1, STEP, 0), END], "baseline mismatch")
        self.assert_invalid(base + [
            ("probe", 1, STEP, 1, UPLOAD_HEAP + 1, 0), END
        ], "baseline mismatch")
        self.assert_invalid(base + [
            ("probe", 1, STEP, 1, UPLOAD_HEAP, STEP),
            ("alloc", UPLOAD_HEAP, 2 * STEP, STEP), END,
        ], "differs from recorded fit")

    def test_best_fit_uses_header(self):
        rows = [
            ("trace_start", 1, 0, 0, 1), ("heap_install", UPLOAD_HEAP, HEAP, 1),
            ("alloc", UPLOAD_HEAP, 2 * STEP, STEP),
            ("alloc", UPLOAD_HEAP, 4 * STEP, STEP),
            ("probe", 1, STEP, 1, UPLOAD_HEAP, 3 * STEP),
            ("alloc", UPLOAD_HEAP, 3 * STEP, STEP), END,
        ]
        self.assertTrue(read_trace(fixture(*rows)).best_fit)
        rows[0] = START
        self.assert_invalid(rows, "baseline mismatch")

    def test_arena_reuse_and_fences(self):
        rows = [
            START, ("arena_install", 9, 64, 6), ("arena_cut", 9, 0, 16, 0, 6),
            ("arena_taken", 9, 1, 7),
            # Appending at the unused end is safe before the earlier fence.
            ("arena_cut", 9, 16, 16, 0, 6),
            ("arena_taken", 9, 1, 8),
            ("fence", 1, 8), ("arena_reset", 9, 8, 1),
            ("arena_cut", 9, 0, 16, 0, 6), SEAL,
        ]
        self.assertEqual(read_trace(fixture(*rows)).arenas[9].waiting, 1)
        bad = rows.copy()
        bad[6] = ("fence", 1, 7)
        self.assert_invalid(bad, "before completed fence")
        bad = rows.copy()
        bad.pop(5)
        self.assert_invalid(bad, "queued pieces")
        bad = rows.copy()
        bad.pop(7)
        self.assert_invalid(bad, "bump offset")

    def test_texture_detach_is_not_a_physical_free(self):
        rows = [
            START, ("arena_install", 9, 64, 2), ("arena_cut", 9, 0, 16, 0, 2),
            ("arena_remove", 9, 2), END,
        ]
        self.assertFalse(read_trace(fixture(*rows)).arenas)

    def test_timestamp_inversion_and_open_prefix(self):
        rows = [
            START,
            ((100, 1), "demand_start", 1, STEP, 8, 0, 0x101),
            ((90, 2), "ram", 999),
            ((120, 0), "checkpoint", 0, 0, 1),
        ]
        trace = read_trace(fixture(*rows))
        self.assertEqual(trace.inversions, 1)
        self.assertEqual(trace.model_time, 101)
        self.assertEqual(trace.physical_report()["open_demands"], 1)
        self.assertEqual(report(trace)["logical_model"]["status"], "unavailable")

    def test_missing_attribution_blocks_model(self):
        rows = [START, ("heap_install", UPLOAD_HEAP, HEAP, 1),
                ("alloc", UPLOAD_HEAP, 0, STEP), END]
        result = report(read_trace(fixture(*rows)))
        self.assertEqual(result["logical_model"]["status"], "unavailable")
        self.assertIn("lack a complete linked", " ".join(result["logical_model"]["reasons"]))

    def test_source_wait_uses_outer_attribution(self):
        rows = [
            START, ("demand_start", 1, STEP, 5), ("demand_start", 2, STEP, 8, 1, 0x101),
            ("source_wait", 2, 5, 100), ("demand_end", 2, 0, 8),
            ("demand_end", 1, 0, 5), END,
        ]
        self.assertEqual(read_trace(fixture(*rows)).source_waits, {5: 100})

    def test_heapfeed_logical_cut_lifecycle(self):
        rows = [
            START, ("demand_start", 1, 256, 5),
            ("logical_cut", 1, 2, 0, 128, 6), SEAL,
            ("logical_cut_end", 2, 1),
            ("logical_cut", 1, 3, 128, 128, 7),
            ("logical_cut_end", 3, 0), ("demand_end", 1, 1, 5), END,
        ]
        result = read_trace(fixture(*rows)).physical_report()["heapfeed_logical_cuts"]
        self.assertEqual(result, {"started": 2, "succeeded": 1,
                                 "cancelled_or_failed": 1, "open": 0,
                                 "bytes_requested": 256, "cancelled_cut_ids": [3]})
        bad = rows.copy()
        bad[4] = ("logical_cut_end", 99, 1)
        self.assert_invalid(bad, "unknown or repeated")

    def test_new_outer_sources(self):
        rows = [START, ("demand_start", 1, STEP, 11),
                ("demand_start", 2, STEP, 12, 1),
                ("demand_start", 3, STEP, 13, 2),
                ("demand_end", 3, 1, 13), ("demand_end", 2, 1, 12),
                ("demand_end", 1, 1, 11), END]
        self.assertEqual(read_trace(fixture(*rows)).physical_report()["open_demands"], 0)

    def test_sealed_prefix_discards_only_valid_tail_and_partial_last_line(self):
        body = "\n".join(fixture(START, SEAL, ("ram", 1), SEAL, ("ram", 2))) + "\n"
        trace = read_sealed_prefix(io.StringIO(body + '{"s": 3, "event": "ra'))
        self.assertEqual(trace.ram_samples, 1)
        self.assertEqual(trace.prefix_selection, {
            "mode": "last sealed prefix", "selected_lines": 4,
            "discarded_complete_lines": 1, "discarded_partial_last_line": True,
            "full_session_claim": False,
        })
        for extra in ('{"s": 3, "event": "ra\n', 'garbage',
                      '{"s": 3, "event": "ram"}'):
            with self.subTest(extra=extra), self.assertRaises(InvalidTrace):
                read_sealed_prefix(io.StringIO(body + extra))

    def test_sealed_prefix_rejects_lost_marker_and_invalid_semantic_tail(self):
        for tail in [
            ("checkpoint", 1, 0, 1),
            ("trace_end", 0, 1, 1),
            ("heap_remove", UPLOAD_HEAP, 1),
        ]:
            with self.subTest(tail=tail), self.assertRaises(InvalidTrace):
                read_sealed_prefix(io.StringIO("\n".join(fixture(START, SEAL, tail))))

    def test_sealed_prefix_gzip_seek(self):
        body = "\n".join(fixture(START, SEAL, ("ram", 1))) + "\n"
        with gzip.GzipFile(fileobj=io.BytesIO(gzip.compress(body.encode()))) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8-sig") as file:
                trace = read_sealed_prefix(file)
        self.assertEqual(trace.ram_samples, 0)
        self.assertEqual(trace.prefix_selection["discarded_complete_lines"], 1)

    def test_reservation_replaces_slot_without_double_count(self):
        rows = [START, ("reserve_limit", 1, 1, 0, 100),
                ("reserve_begin", 1, 1, 1), ("heap_install", UPLOAD_HEAP, HEAP, 1, 1),
                ("reserve_end", 1, 1), END]
        result = read_trace(fixture(*rows)).physical_report()["upload_reservations"]
        self.assertEqual(result["installed"], 1)
        self.assertEqual(result["peak_empty_plus_reserved_observed"], 1)
        self.assertFalse(result["active_at_seal"])
        self.assert_invalid(rows[:3] + [("reserve_end", 1, 1), END], "outcome")
        self.assert_invalid(rows[:3] + [("reserve_begin", 1, 1, 1), END], "duplicate")
        self.assert_invalid(rows[:2] + [
            ("heap_install", UPLOAD_HEAP, HEAP, 1),
            ("reserve_begin", 1, 1, 1), END], "policy cap")
        self.assert_invalid(rows[:3] + [("reserve_limit", 1, 1, 0, 100), END], "state")

    def test_arena_activation_and_origin(self):
        rows = [START, ("demand_start", 1, 64, 4), ("demand_end", 1, 1, 4),
                ("arena_install", 9, 64, 4, 1, 1),
                ("arena_activate", 9, 4), ("arena_cut", 9, 0, 16, 0, 4), END]
        trace = read_trace(fixture(*rows))
        self.assertEqual(trace.arena_activations, 1)
        self.assertEqual(trace.source_report()["texture_ahead"]["origin_arena_installs"], 1)
        self.assert_invalid(rows[:4] + rows[5:], "before activation")
        self.assert_invalid(rows[:5] + [("arena_activate", 9, 4), END], "standby")
        self.assert_invalid(rows[:3] + [("arena_install", 9, 64, 4, 1, 99), END], "origin")

    def test_source_full_durations_and_inclusive_allocations(self):
        rows = [START, ("demand_start", 1, STEP, 13),
                ("demand_start", 2, STEP, 8, 1, 0x101),
                ("probe", 1, STEP, 0), ("driver_begin", 3, 1, HEAP, 0, 2),
                ("driver_end", 3, 1, HEAP, 0, 1),
                ("heap_install", UPLOAD_HEAP, HEAP, 1),
                ("alloc", UPLOAD_HEAP, 0, STEP, 2, 1),
                ("demand_end", 2, 1, 8), ("demand_end", 1, 1, 13), END]
        trace = read_trace(fixture(*rows))
        source = trace.source_report()
        self.assertEqual(source["physical"]["parent_driver_calls"], 1)
        self.assertEqual(source["physical"]["direct_allocs"], 1)
        self.assertEqual(source["host_upload"]["direct_allocs"], 0)
        self.assertEqual(source["host_upload"]["inclusive_allocs"], 1)
        self.assertEqual(source["host_upload"]["p999_duration_ns"], 8_000_000)
        self.assert_invalid(rows[:4] + [("driver_begin", 3, 1, HEAP, 0, 99), END], "not active")


class ModelTests(unittest.TestCase):
    def test_singleflight_rechecks_before_making_redundant_heaps(self):
        requests = [Request(i, i, 32 * MIB, None, None) for i in range(4)]
        concurrent = simulate(requests, Policy(False, "1", False), 10)
        serial = simulate(requests, Policy(True, "1", False), 10)
        self.assertEqual(concurrent["driver_calls"], 4)
        self.assertEqual(concurrent["redundant_driver_calls"], 3)
        self.assertEqual(serial["driver_calls"], 1)
        self.assertEqual(serial["peak_installed_bytes"], HEAP)
        self.assertEqual(serial, simulate(requests, Policy(True, "1", False), 10))

    def test_cannot_reuse_before_recorded_return(self):
        requests = [Request(i, i, 32 * MIB, 1, 100) for i in range(4)]
        requests.append(Request(5, 50, 32 * MIB, None, None))
        result = simulate(requests, Policy(True, "1", False), 10)
        self.assertEqual(result["driver_calls"], 2)
        self.assertEqual(result["peak_installed_bytes"], 2 * HEAP)

    def test_failed_probe_and_no_growth_branch_divergence(self):
        requests = [
            Request(1, 0, STEP, None, None, False, False),
            Request(2, 1, STEP, None, None),
            Request(3, 20, STEP, None, None, False, False),
        ]
        result = simulate(requests, Policy(True, "1", False), 10)
        self.assertEqual(result["driver_calls"], 1)
        self.assertEqual(result["unsupported_branch_divergences"], 1)

    def test_cutoff_keeps_pending_requests_out_of_percentiles(self):
        requests = [Request(1, 0, STEP, None, None)]
        result = simulate(requests, Policy(True, "1", False), 10, end_ns=5)
        self.assertEqual(result["requests_pending_at_seal"], 1)
        self.assertEqual(result["requests_completed"], 0)
        self.assertIsNone(result["p95_request_wait_ms"])


if __name__ == "__main__":
    unittest.main()
