#pragma once

// ---------------------------------------------------------------------------
// tiles.h – the occupancy tile layout shared by Canvas and VoroOptimizer.
//
// Voxel (i, j) covers [i, i+1) x [j, j+1) * voxelSize. Voxels are grouped in
// 8x8 tiles with one uint64_t mask each, stored row-major over the domain:
// voxel (i, j) is in tile (Of(i), Of(j)) at bit Bit(i, j) = (j & 7) * 8 + (i & 7).
// ---------------------------------------------------------------------------
#include <cstddef>
#include <cstdint>
#include <vector>

namespace voromesh::tiles {

inline constexpr int kLog2 = 3;
inline constexpr int kSize = 1 << kLog2; // voxels per tile side
static_assert(kSize * kSize == 64, "one uint64_t mask per tile");

/// The tile coordinate of voxel coordinate v (an arithmetic shift, so it
/// rounds down for negative v too).
inline int Of(int v) { return v >> kLog2; }

/// Bit of voxel (i, j) within its tile's mask.
inline int Bit(int i, int j) { return ((j & (kSize - 1)) << kLog2) | (i & (kSize - 1)); }

/// Whether voxel (i, j) is set in row-major masks with `tilesX` tiles per row.
/// No bounds check: (i, j) must lie in the domain.
inline bool Test(const std::vector<uint64_t> &masks, int tilesX, int i, int j)
{
    return masks[size_t(Of(j)) * tilesX + Of(i)] >> Bit(i, j) & 1;
}

} // namespace voromesh::tiles
