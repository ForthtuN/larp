# Heap – custom Larp 1.3.1

Arbetsyta: `heap`, branch [work/heap-v28](https://github.com/ForthtuN/larp/tree/work/heap-v28).
Bas: [1.3.1 stable custom](https://github.com/ForthtuN/larp/tree/v1.3.1-stable-custom).

## Egna ändringar

- Heap V2.4–V2.6: kompaktering, cache trim, bounded reserve credit och Scratch-integration.
- [Heap V2.7](https://github.com/ForthtuN/larp/commit/1adbb02fd29fb5ce41f76a58c162af746a028d4a): en 32 MiB standby-arena, begränsad upload-heap-retention.
- [Heap V2.8](https://github.com/ForthtuN/larp/commit/f4c3943983cd272fd7b3fd7e5613153c1d90d8f4): samma allocator, singleflight för obligatorisk upload-tillväxt och snabbare NoFit-återhämtning.
- Valbara V2.8-tillägg i denna branch: backing-heap-precreation och råa title-present-frametimes. Kräver CI och speltest.
- RCAS inklusive zero-copy, DualSense-haptikfix, PS5-prompts och streamingdiagnostik bevaras.

## Integrerade externa PR:er

Länkarna går till den [verifierade custom-integrationen](https://github.com/ForthtuN/larp/commit/90b9c952da37e954c54052ffc0d0c1223f78c90c), inte till obekräftade upstream-PR-adresser.

| PR | Innehåll | Installerat läge |
|---|---|---|
| [#5496](https://github.com/ForthtuN/larp/commit/90b9c952da37e954c54052ffc0d0c1223f78c90c) | Scratch VRAM budget / safe reservation | På |
| [#5498](https://github.com/ForthtuN/larp/commit/90b9c952da37e954c54052ffc0d0c1223f78c90c) | CPU: Pager, Shadow, Watch | På |
| [#5499](https://github.com/ForthtuN/larp/commit/90b9c952da37e954c54052ffc0d0c1223f78c90c) | Isolerad zero-copy sharpening, utan O3/MVFG | På |
| [#4573](https://github.com/ForthtuN/larp/commit/90b9c952da37e954c54052ffc0d0c1223f78c90c) | Rohan Placed RT | På |
| [#4020](https://github.com/ForthtuN/larp/commit/90b9c952da37e954c54052ffc0d0c1223f78c90c) | Streamline Parallel | På |

## Status

Installerat: [stable CI 48872110547](https://github.com/ForthtuN/larp/actions/runs/48872110547), V2.7 på, V2.8 av. Alias sharing och äldre VRAM heap fix är av. Grund-V2.8 är [tidigare CI-verifierad](https://github.com/ForthtuN/larp/actions/runs/48768119724); de två nya tilläggen är inte installerade.

V2.8 väljs med `LARP_HEAP_V28=1`; `LARP_HEAP_V28_PRECREATE=1` kräver V2.8. `LARP_FRAME_TIMES=1` är oberoende. Endast GitHub Actions för byggen/tester. Inga ändringar i andra agenters worktrees.
