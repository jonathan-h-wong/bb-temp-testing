#pragma once

// ---------------------------------------------------------------------------
// canvas.h – the authoritative 2D shape: surface points + inside/outside.
//
// Voxels are grouped in 8x8 tiles (the layout is in tiles.h):
//   * Occupancy: a dense row-major array of tile masks over the domain, bit
//     set = voxel centre inside the object (128 KB at 1024^2).
//   * Surface: a sparse hash map of the tiles the boundary passes through.
//     Each surface voxel holds the mean of the boundary samples inside it (a
//     sub-voxel surface point) and that point's ID.
// Both are addressed the same way: voxel (i, j) is tile (tx, ty) =
// (tiles::Of(i), tiles::Of(j)), bit tiles::Bit(i, j), and
//   occupancy  mInside[ty * mTilesX + tx] >> bit & 1
//   surface    mSurface[TileKey(tx, ty)]: .mask >> bit & 1, .points[bit], .ids[bit]
// They hold independent facts (a surface voxel can be inside or outside), and
// each edit pass updates one of them.
//
// Point IDs. A surface point's ID indexes the flat Points() array (what the
// optimiser fits to) and PointLabels() (its connected component). A point
// keeps its ID until it is deleted; a rim sample landing in an existing
// point's voxel moves that point in place. Freed IDs are reused by later
// points. Edits report the point IDs and occupancy tiles they changed, so
// only those need to be copied to the optimiser.
// ---------------------------------------------------------------------------
#include "voromesh/region.h"
#include "voromesh/shape2d.h"
#include "voromesh/tiles.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace voromesh {

class Canvas
{
public:
    struct SurfaceTile
    {
        uint64_t mask = 0;
        Vec2     points[tiles::kSize * tiles::kSize];
        int      ids[tiles::kSize * tiles::kSize]; // point ID of each surface voxel
    };

    struct Edit
    {
        std::vector<int> dirtyPoints;             // IDs of points added, moved or deleted
        CellRect         tiles;                   // occupancy tiles rewritten
        int removed = 0, added = 0, flipped = 0;  // surface points, occupancy voxels

        bool Changed() const { return removed + added + flipped > 0; }
    };

    Canvas(float width, float height, float voxelSize);

    /// Replaces the canvas with a closed polygon: its outline becomes the
    /// surface and its interior (by voxel centre) the occupancy.
    void RasterizeShape(const std::vector<Vec2> &polygon);

    /// Stamps a disc. Its interior becomes `inside` (false = carve, true =
    /// add), surface points strictly inside it are deleted, and its rim
    /// becomes surface wherever it previously lay on the other side (inside
    /// the object when carving, outside when adding).
    Edit StampDisc(Vec2 center, float radius, bool inside);

    bool InDomain(int i, int j) const { return i >= 0 && j >= 0 && i < mVoxelsX && j < mVoxelsY; }
    bool IsInside(int i, int j) const;
    bool IsSurface(int i, int j) const;

    /// Surface point positions, indexed by point ID; {-1, -1} marks a free ID.
    const std::vector<Vec2> &Points() const { return mPoints; }
    /// Connected-component label per point ID, -1 for free IDs and for points
    /// not labelled yet (every new point starts at -1).
    const std::vector<int> &PointLabels() const { return mPointLabels; }
    void                    SetPointLabel(int id, int label) { mPointLabels[id] = label; }
    const std::vector<uint64_t> &InsideMasks() const { return mInside; }

    int    TilesX() const { return mTilesX; }
    int    TilesY() const { return mTilesY; }
    float  VoxelSize() const { return mVoxelSize; }
    size_t SurfaceCount() const { return mSurfaceCount; }
    size_t SurfaceTileCount() const { return mSurface.size(); }

private:
    struct Accum; // mean of the curve samples that land in one voxel
    using VoxelSamples = std::unordered_map<uint64_t, Accum>; // by voxel key

    struct VoxelRange
    {
        int i0, j0, i1, j1; // inclusive
    };

    static uint64_t TileKey(int tx, int ty) { return (uint64_t(uint32_t(ty)) << 32) | uint32_t(tx); }

    int  AllocPoint(Vec2 p);
    void FreePoint(int id);

    // The four stages of StampDisc, in order.
    VoxelSamples SampleRim(Vec2 c, float radius, bool inside) const;
    void         DeleteSurfaceInDisc(Vec2 c, float radius, const VoxelRange &range, Edit &e);
    void         FillDisc(Vec2 c, float radius, const VoxelRange &range, bool inside, Edit &e);
    void         AddRimSurface(const VoxelSamples &rim, Edit &e);

    float mVoxelSize;
    int   mVoxelsX, mVoxelsY, mTilesX, mTilesY;

    std::vector<uint64_t>                     mInside;
    std::unordered_map<uint64_t, SurfaceTile> mSurface;
    size_t                                    mSurfaceCount = 0;

    std::vector<Vec2> mPoints;      // per point ID
    std::vector<int>  mPointLabels; // per point ID
    std::vector<int>  mFreeIds;
};

} // namespace voromesh
