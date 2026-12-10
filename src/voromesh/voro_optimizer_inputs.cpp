// VoroOptimizer inputs: the targets, the canvas occupancy and the generators
// coming in, and the occupancy queries extraction makes. See voro_optimizer.h.

#include "voromesh/tiles.h"
#include "voromesh/voro_optimizer.h"

#include <cmath>

namespace voromesh {

VoroOptimizer::VoroOptimizer(float width, float height, float spacing, const OptimizerParams &params)
    : mWidth(width), mHeight(height), mSpacing(spacing), mParams(params)
{
}

// ---------------------------------------------------------------------------
// Targets
// ---------------------------------------------------------------------------
void VoroOptimizer::SetTargets(const std::vector<Vec2> &points)
{
    mTargets     = points;
    mOwnersValid = false;
}

// A deleted point needs no box: Extract() clears the owner of every free ID.
// A new or moved point is marked dirty where it is now, so its owner is found.
void VoroOptimizer::UpdateTargets(const std::vector<int> &dirtyIds, const std::vector<Vec2> &points)
{
    if (points.size() > mTargets.size())
        mTargets.resize(points.size(), Vec2{-1.0f, -1.0f});
    Box moved;
    for (int id : dirtyIds) {
        mTargets[id] = points[id];
        if (points[id].x >= 0.0f)
            moved = moved.Union(Box::Around(points[id], 0.0f));
    }
    mDirty.Add(moved);
}

// ---------------------------------------------------------------------------
// Occupancy
// ---------------------------------------------------------------------------
void VoroOptimizer::SetOccupancy(const std::vector<uint64_t> &masks, int tilesX, int tilesY, float voxelSize)
{
    mOccupancy  = masks;
    mTilesX     = tilesX;
    mTilesY     = tilesY;
    mVoxelSize  = voxelSize;
    mInvVoxel   = 1.0f / voxelSize;
    mCellsValid = false;
    mTileClass.resize(size_t(tilesX) * tilesY);
    UpdateTileClass(CellRect{0, 0, tilesX, tilesY});
}

void VoroOptimizer::UpdateOccupancy(const std::vector<uint64_t> &masks, const CellRect &tiles)
{
    const CellRect t = tiles.Clamped(mTilesX, mTilesY);
    for (int ty = t.y0; ty < t.y1; ++ty)
        for (int tx = t.x0; tx < t.x1; ++tx)
            mOccupancy[size_t(ty) * mTilesX + tx] = masks[size_t(ty) * mTilesX + tx];
    UpdateTileClass(t);
    mDirty.Add(CellsBox(t, tiles::kSize * mVoxelSize));
}

void VoroOptimizer::UpdateTileClass(const CellRect &tiles)
{
    for (int ty = tiles.y0; ty < tiles.y1; ++ty)
        for (int tx = tiles.x0; tx < tiles.x1; ++tx) {
            uint64_t w = mOccupancy[size_t(ty) * mTilesX + tx];
            mTileClass[size_t(ty) * mTilesX + tx] = w == 0 ? 0 : w == ~uint64_t(0) ? 1 : 2;
        }
}

// Deep if every canvas tile overlapping the square of half-width
// reach::kBand * spacing around g has the same uniform label (tiles outside
// the domain count as outside). Whole tiles make the window slightly larger,
// which only errs towards the band.
int VoroOptimizer::Classify(Vec2 g) const
{
    float d   = reach::kBand * mSpacing;
    int   tx0 = tiles::Of(int(std::floor((g.x - d) * mInvVoxel))), tx1 = tiles::Of(int(std::floor((g.x + d) * mInvVoxel)));
    int   ty0 = tiles::Of(int(std::floor((g.y - d) * mInvVoxel))), ty1 = tiles::Of(int(std::floor((g.y + d) * mInvVoxel)));
    int   cls = -1;
    for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx) {
            int c = (tx < 0 || ty < 0 || tx >= mTilesX || ty >= mTilesY) ? 0 : mTileClass[size_t(ty) * mTilesX + tx];
            if (c == 2)
                return -1;
            if (cls < 0)
                cls = c;
            else if (c != cls)
                return -1;
        }
    return cls;
}

bool VoroOptimizer::Occupied(Vec2 p) const
{
    int i = int(std::floor(p.x * mInvVoxel)), j = int(std::floor(p.y * mInvVoxel));
    if (i < 0 || j < 0 || tiles::Of(i) >= mTilesX || tiles::Of(j) >= mTilesY)
        return false;
    return tiles::Test(mOccupancy, mTilesX, i, j);
}

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------
void VoroOptimizer::SetGenerators(const Vec2 *generators, int gridW, int gridH, float gridCellSize)
{
    int n         = gridW * gridH;
    mGridW        = gridW;
    mGridH        = gridH;
    mGridCellSize = gridCellSize;
    mGenerators.assign(generators, generators + n);
    mAdamM.assign(n, Vec2{0, 0});
    mAdamV.assign(n, Vec2{0, 0});
    mCellsValid = false;
    BeginSchedule(mParams.iterations);
}

void VoroOptimizer::UpdateGenerators(const Vec2 *generators, const CellRect &cells)
{
    const CellRect c = cells.Clamped(mGridW, mGridH);
    for (int cy = c.y0; cy < c.y1; ++cy)
        for (int cx = c.x0; cx < c.x1; ++cx)
            mGenerators[size_t(cy) * mGridW + cx] = generators[size_t(cy) * mGridW + cx];
    mDirty.Add(CellsBox(c, mGridCellSize));
}

} // namespace voromesh
