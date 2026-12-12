// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released; LICENSE.txt, NOTICES.txt), as C functions for `larp_gpu::texheap`.
//
// A texture is placed in a piece of a heap of one of three pools of the allocator's: by what the heap
// may hold (textures that are targets, and those that are not: as the lowest heap tier wants them),
// and the textures placed on 4 KiB apart from the others (below). With `split` (opt-in,
// `LARP_TEX_POOLS=split`) the textures that are not targets are cut further by size, into five pools
// (`Heaps`); without it every pool's heaps are a block, as they were before the split was added.
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last.
#include "D3D12MemAlloc.h"
#include "placement_diag.h"

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

struct Heaps {
    D3D12MA::Allocator* allocator;
    // Without `split`: [0] non-RT, [1] RT / DS targets, [2] tiny 4 KiB-aligned non-RT, each of `block`
    // heaps, and non-RT textures over a block committed; [3] and [4] are not made.
    // With `split`, size-segregated pools to bound external fragmentation:
    // [0] medium non-RT (<= 1 MiB, 64 KiB aligned)       -> block / 2 (16 MiB on 8 GB, 32 MiB on 12+ GB)
    // [1] RT / DS targets (<= block)                      -> block     (32 MiB on 8 GB, 64 MiB on 12+ GB)
    // [2] tiny 4 KiB-aligned non-RT (<= 128 KiB)          -> block / 4 (8 MiB on 8 GB, 16 MiB on 12+ GB)
    // [3] large non-RT (1 MiB < size <= 4 MiB)            -> block / 2 (16 MiB on 8 GB, 32 MiB on 12+ GB)
    // [4] xlarge non-RT (4 MiB < size <= 16 MiB)          -> block     (32 MiB on 8 GB, 64 MiB on 12+ GB)
    // Non-RT textures > 16 MiB use committed heaps so freeing returns 100% VRAM immediately.
    D3D12MA::Pool* pools[5];
    UINT64 block;
    BOOL split;
    BOOL tuning;
    BOOL compact;
};

static const UINT64 MEDIUM_MOST = 1ULL << 20;   // 1 MiB
static const UINT64 LARGE_MOST  = 4ULL << 20;   // 4 MiB
static const UINT64 XLARGE_MOST = 16ULL << 20;  // 16 MiB

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The allocator and its pools of heaps (size-segregated with `split`).
extern "C" HRESULT larp_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, BOOL split, BOOL tuning, BOOL compact,
                                          Heaps** heaps) {
    *heaps = nullptr;
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps made = {};
    made.block = block;
    made.split = split ? TRUE : FALSE;
    made.tuning = tuning ? TRUE : FALSE;
    made.compact = compact && !split;
    const UINT64 tiny_block = split && block >= (16ULL << 20) ? (block / 4) : block;
    const UINT64 med_block  = split && block >= (16ULL << 20) ? (block / 2) : block;
    const UINT64 block_sizes[5] = { med_block, block, tiny_block, med_block, block };
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made.allocator);
    for (int i = 0; SUCCEEDED(hr) && i < (split ? 5 : 3); ++i) {
        // No `D3D12MA_RECOMMENDED_POOL_FLAGS` (`POOL_FLAG_MSAA_TEXTURES_ALWAYS_COMMITTED`): with it the
        // pool's heaps take the 64 KiB alignment, and an MSAA target, which `place()` allocates with no
        // resource description (so the allocator never commits it), is then refused by
        // `CreatePlacedResource`. Without it the target pool's heaps keep the 4 MiB MSAA alignment.
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(i == 1) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        pool.BlockSize = block_sizes[i];
        hr = made.allocator->CreatePool(&pool, &made.pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made.pools)
            if (pool) pool->Release();
        if (made.allocator) made.allocator->Release();
        return hr;
    }
    *heaps = new Heaps(made);
    return S_OK;
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// DirectX-Headers exposes the COM return buffer explicitly on Windows GNU.
static D3D12_RESOURCE_ALLOCATION_INFO allocation_info(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
    placement_diag::Measure timing(&PlacementDiag::info_us, &PlacementDiag::info_calls);
#if defined(_MSC_VER) || !defined(_WIN32)
    return device->GetResourceAllocationInfo(0, 1, desc);
#else
    D3D12_RESOURCE_ALLOCATION_INFO info;
    return *device->GetResourceAllocationInfo(&info, 0, 1, desc);
#endif
}

static HRESULT allocate_memory(Heaps* heaps, const D3D12MA::ALLOCATION_DESC* desc,
                               const D3D12_RESOURCE_ALLOCATION_INFO* info, D3D12MA::Allocation** piece) {
    placement_diag::Measure timing(&PlacementDiag::allocate_us, &PlacementDiag::allocate_calls);
    return heaps->allocator->AllocateMemory(desc, info, piece);
}

static HRESULT create_placed(ID3D12Device* device, ID3D12Heap* heap, UINT64 offset,
                             const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                             ID3D12Resource** texture) {
    placement_diag::Measure timing(&PlacementDiag::placed_us, &PlacementDiag::placed_calls, true);
    return device->CreatePlacedResource(heap, offset, desc, state, nullptr, IID_PPV_ARGS(texture));
}

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
static bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = allocation_info(device, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `larp_d3d12ma_texture`'s, without the 4.
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     ID3D12Resource** texture, UINT32* how, UINT64* out_heap_id, UINT32* out_pool) {
    *texture = nullptr;
    *how = 0;
    if (out_heap_id) *out_heap_id = 0;
    if (out_pool) *out_pool = 0xFF;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr;
    UINT32 pool_idx = 0xFF;
    const UINT64 committed_over =
        target || !heaps->split ? heaps->block : (heaps->block < XLARGE_MOST ? heaps->block : XLARGE_MOST);
    if (info->SizeInBytes > committed_over) {
        // A heap of its own makes a heap, so without `grow` the texture first takes room in the
        // heaps there are: a non-target up to a block fits the xlarge pool's heaps (targets over a
        // block, and anything larger, fit none). Only where none has room is its own heap made all
        // the same, counted as both (`how` 3).
        hr = E_OUTOFMEMORY;
        if (!grow && info->SizeInBytes <= heaps->block && !target) {
            D3D12MA::ALLOCATION_DESC in = {};
            in.CustomPool = heaps->pools[4];
            in.Flags = D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY | D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
            hr = allocate_memory(heaps, &in, info, &piece);
            if (SUCCEEDED(hr)) pool_idx = 4;
        }
        if (FAILED(hr)) {
            D3D12MA::ALLOCATION_DESC own = {};
            own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
            own.ExtraHeapFlags = holds(target);
            own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
            hr = allocate_memory(heaps, &own, info, &piece);
            *how = grow || !(heaps->tuning || heaps->split) ? 2 : 3;
        }
    } else {
        if (!heaps->split) {
            pool_idx = on_small ? 2 : target;
        } else if (target) {
            pool_idx = 1;
        } else if (on_small) {
            pool_idx = 2;
        } else if (info->SizeInBytes <= MEDIUM_MOST) {
            pool_idx = 0;
        } else if (info->SizeInBytes <= LARGE_MOST) {
            pool_idx = 3;
        } else {
            pool_idx = 4;
        }
        D3D12MA::ALLOCATION_DESC in = {};
        // Best fit is part of the old tuning, split and compaction experiments.
        // Keep RC4's default strategy when all three are off.
        const D3D12MA::ALLOCATION_FLAGS strategy = (heaps->tuning || heaps->split || heaps->compact)
            ? D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY : D3D12MA::ALLOCATION_FLAG_NONE;
        in.CustomPool = heaps->pools[pool_idx];
        in.Flags = strategy | (grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE);
        hr = allocate_memory(heaps, &in, info, &piece);
        if (FAILED(hr) && !grow) {
            in.Flags = strategy;
            hr = allocate_memory(heaps, &in, info, &piece);
            *how = 1;
        }
    }
    if (FAILED(hr)) return hr;
    ID3D12Heap* const heap = piece->GetHeap();
    hr = create_placed(device, heap, piece->GetOffset(), desc, state, texture);
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    if (SUCCEEDED(hr) && (*how & 2) == 0 && pool_idx < 5) {
        if (out_heap_id) *out_heap_id = reinterpret_cast<UINT64>(heap);
        if (out_pool) *out_pool = pool_idx;
    }
    // The texture holds the piece now; where it does not, this gives the piece back.
    piece->Release();
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    return hr;
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than its pools' heaps gets a heap of its own (`how` 2); without `grow` it takes room in
// the heaps there are where one can hold it, and a heap of its own made all the same is `how` 3. `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
extern "C" HRESULT larp_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved,
                                           UINT64* out_heap_id, UINT32* out_pool, PlacementDiag* diag) {
    placement_diag::Request request(diag);
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    if (out_heap_id) *out_heap_id = 0;
    if (out_pool) *out_pool = 0xFF;
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = allocation_info(device, &desc);
    if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    if (on_4k(device, &desc, &info)) {
        *bytes = info.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info, true, state, grow, texture, how, out_heap_id, out_pool))) {
            *how += 4;
            *saved = whole.SizeInBytes - info.SizeInBytes;
            return S_OK;
        }
        desc.Alignment = 0;
    }
    *bytes = whole.SizeInBytes;
    return place(heaps, device, &desc, &whole, false, state, grow, texture, how, out_heap_id, out_pool);
}

// Only used by the pressure-driven relocation path. It reads the real
// D3D12MA block occupancy, including allocations not tracked by Hosted.
extern "C" BOOL larp_d3d12ma_piece_stats(ID3D12Resource* texture, UINT64* out);

// A move stays in the source pool, uses an existing block, and must land
// in a strictly fuller block BEFORE creating the destination resource.
// Use the original D3D12 description (including 4 KiB alignment).
extern "C" HRESULT larp_d3d12ma_relocate(Heaps* heaps, ID3D12Device* device, ID3D12Resource* source,
                                            D3D12_RESOURCE_STATES state, UINT64 avoid_heap,
                                            UINT32 source_pool, UINT64 source_bytes, UINT64 expected_live, UINT64 expected_count,
                                            ID3D12Resource** texture, UINT64* bytes,
                                            UINT64* out_heap_id, UINT32* out_pool, PlacementDiag* diag) {
    placement_diag::Request request(diag);
    *texture = nullptr;
    if (bytes) *bytes = 0;
    if (out_heap_id) *out_heap_id = 0;
    if (out_pool) *out_pool = 0xFF;
    if (!heaps->compact || heaps->split || !source || (source_pool != 0 && source_pool != 2)) return E_INVALIDARG;

    UINT64 src[5] = {};
    if (!larp_d3d12ma_piece_stats(source, src) || src[0] != avoid_heap || src[1] != source_bytes ||
        src[2] != heaps->block || src[3] != expected_live || src[4] != expected_count ||
        source_bytes == 0 || src[3] > src[2] || src[1] > src[3]) return E_ABORT;

#if defined(_MSC_VER) || !defined(_WIN32)
    const D3D12_RESOURCE_DESC desc = source->GetDesc();
#else
    D3D12_RESOURCE_DESC desc;
    source->GetDesc(&desc);
#endif
    if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        return E_INVALIDARG;
    const auto info = allocation_info(device, &desc);
    if (info.SizeInBytes != source_bytes || info.SizeInBytes > heaps->block ||
        (source_pool == 2) != (info.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT)) return E_ABORT;

    D3D12MA::ALLOCATION_DESC in = {};
    in.CustomPool = heaps->pools[source_pool];
    in.Flags = D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY | D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr = allocate_memory(heaps, &in, &info, &piece);
    if (FAILED(hr)) return hr;
    ID3D12Heap* const heap = piece->GetHeap();
    const UINT64 got_heap = reinterpret_cast<UINT64>(heap);
    D3D12MA::Statistics dst = {};
    // The destination statistics include the just-reserved piece. Subtract
    // it so a move cannot make an equally sparse destination appear fuller.
    // Recheck the source too; a streaming worker may have changed occupancy.
    const bool profitable = got_heap != 0 && got_heap != avoid_heap &&
        piece->GetContainingBlockStatistics(&dst) && dst.BlockBytes == src[2] &&
        dst.AllocationBytes <= dst.BlockBytes && dst.AllocationBytes >= source_bytes &&
        larp_d3d12ma_piece_stats(source, src) && src[0] == avoid_heap &&
        src[2] == heaps->block && src[3] == expected_live && src[4] == expected_count &&
        dst.AllocationBytes - source_bytes > src[3];
    if (!profitable) {
        piece->Release();
        return E_ABORT;
    }

    ID3D12Resource* res = nullptr;
    hr = create_placed(device, heap, piece->GetOffset(), &desc, state, &res);
    if (SUCCEEDED(hr)) hr = res->SetPrivateDataInterface(PIECE, piece);
    piece->Release();
    if (FAILED(hr)) {
        if (res) res->Release();
        return hr;
    }
    *texture = res;
    if (bytes) *bytes = info.SizeInBytes;
    if (out_heap_id) *out_heap_id = got_heap;
    if (out_pool) *out_pool = source_pool;
    return S_OK;
}

// Per-pool D3D12MA statistics for compaction decisions and diagnostics.
extern "C" void larp_d3d12ma_compact_pool_stats(Heaps* heaps, UINT64 blocks[3], UINT64 block_bytes[3],
                                          UINT64 alloc_bytes[3], UINT64 alloc_counts[3]) {
    for (int i = 0; i < 3; ++i) {
        D3D12MA::Statistics s = {};
        heaps->pools[i]->GetStatistics(&s);
        blocks[i] = s.BlockCount;
        block_bytes[i] = s.BlockBytes;
        alloc_bytes[i] = s.AllocationBytes;
        alloc_counts[i] = s.AllocationCount;
    }
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own counts; no pass over its heaps).
extern "C" void larp_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    *all = own.Stats.BlockBytes;
    *taken = own.Stats.AllocationBytes;
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then). What
// `larp_d3d12ma_bytes` counts beyond these bytes is in heaps of one texture.
extern "C" void larp_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes) {
    *count = 0;
    *bytes = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        if (!pool) continue;
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
    }
}

// Pool `index`'s heaps: their count and bytes, and the pieces taken from them (for the tests of the
// routing above, which assert the pool a texture lands in).
extern "C" void larp_d3d12ma_pool_stats(Heaps* heaps, UINT32 index, UINT64* count, UINT64* bytes, UINT64* pieces) {
    *count = 0;
    *bytes = 0;
    *pieces = 0;
    if (index >= sizeof(heaps->pools) / sizeof(heaps->pools[0]) || !heaps->pools[index]) return;
    D3D12MA::Statistics s = {};
    heaps->pools[index]->GetStatistics(&s);
    *count = s.BlockCount;
    *bytes = s.BlockBytes;
    *pieces = s.AllocationCount;
}

// Releases the pools and the allocator `larp_d3d12ma_create` made, with their heaps; every texture
// placed in them must be released first (each holds its piece). The layer keeps its allocator for
// the run; this is for the tests, which make one per case.
extern "C" void larp_d3d12ma_destroy(Heaps* heaps) {
    if (!heaps) return;
    for (D3D12MA::Pool* pool : heaps->pools)
        if (pool) pool->Release();
    if (heaps->allocator) heaps->allocator->Release();
    delete heaps;
}

// A resource keeps its Allocation alive through PIECE. This snapshot
// takes the allocator's read lock; it does not change residency.
extern "C" BOOL larp_d3d12ma_piece_stats(ID3D12Resource* texture, UINT64* out) {
    IUnknown* unknown = nullptr;
    UINT size = sizeof(unknown);
    if (FAILED(texture->GetPrivateData(PIECE, &size, &unknown)) || !unknown)
        return FALSE;
    auto* piece = static_cast<D3D12MA::Allocation*>(unknown);
    D3D12MA::Statistics stats = {};
    ID3D12Heap* heap = piece->GetHeap();
    const bool ok = heap && piece->GetContainingBlockStatistics(&stats);
    if (ok) {
        out[0] = reinterpret_cast<UINT_PTR>(heap);
        out[1] = piece->GetSize();
        out[2] = stats.BlockBytes;
        out[3] = stats.AllocationBytes;
        out[4] = stats.AllocationCount;
    }
    // GetPrivateData AddRefs an interface set with SetPrivateDataInterface.
    unknown->Release();
    return ok ? TRUE : FALSE;
}

// Current local allocations and blocks: allocator budget statistics, no heap walk.
extern "C" void larp_d3d12ma_counts(Heaps* heaps, UINT64* allocations, UINT64* blocks) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    *allocations = own.Stats.AllocationCount;
    *blocks = own.Stats.BlockCount;
}
