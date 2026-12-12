"""Generate a dependency-free harness from the exact checked-out Rust helpers.

Fail closed if a source boundary changes. Never fall back to copied algorithms.
The benchmark's heap lifecycle and synthetic workloads are explicitly models.
"""
import hashlib
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[2]
source = root / "crates/larp-gpu/src/heaps.rs"
out = pathlib.Path(sys.argv[1])
src = source.read_text(encoding="utf-8")


def section(start, end, text=src):
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit(f"heap source changed; review extraction: {start!r}, {end!r}")
    a, b = text.index(start), text.index(end)
    if a >= b:
        raise SystemExit(f"heap source boundary reversed: {start!r}")
    return text[a:b]


parts = [
    section("const HEAP: u64", "/// Where a buffer's memory is"),
    section("#[derive(Clone, Copy, PartialEq, Eq)]\n#[repr(usize)]", "impl Kind {"),
    section("struct Free {", "#[derive(Default)]\nstruct Pool {"),
    section("const PRECREATE_QUIET_MS:", "fn growth_clock_ms()"),
    section("fn precreate_quiet(", "fn precreate_may_start()"),
    section("#[derive(Default)]\nstruct GrowthStats {", "static UPLOAD_GROWTH_STATS:"),
    section("enum Probe<T> {", "fn pools()"),
    section("const EXTRA_UPLOAD_RAM_FLOOR:", "impl Pool {"),
    section("fn try_precreate_gate(", "static LAST_COLD_CHECK:"),
    section("fn cold_trim_eligible(", "fn kind_name("),
]
test_marker = "#[cfg(test)]\nmod tests {"
if src.count(test_marker) != 1:
    raise SystemExit("heap test module boundary changed")
parts.append(src[src.index(test_marker):])
search_hash = ""
if len(sys.argv) == 3:
    # Keep the existing lifecycle model, but test the exact pure search
    # implementation from the diagnostic revision (without Windows APIs).
    search_source = pathlib.Path(sys.argv[2])
    search_text = search_source.read_text(encoding="utf-8")
    parts[2] = section("struct Free {", '#[path = "heap_search_diag.rs"]', search_text)
    search_hash = "// search source SHA256: " + hashlib.sha256(search_source.read_bytes()).hexdigest() + "\n"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(
    "// Generated from heaps.rs; exact source slices.\n"
    + "// source SHA256: " + hashlib.sha256(source.read_bytes()).hexdigest() + "\n"
    + search_hash
    + "\n".join(parts),
    encoding="utf-8",
)
print(f"Extracted production helpers and original unit tests: {out}")
