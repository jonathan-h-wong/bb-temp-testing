#include "voromesh/canvas.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <tuple>

namespace voromesh {

struct Canvas::Accum
{
    double sx = 0.0, sy = 0.0;
    int    n  = 0;

    void Add(float x, float y)
    {
        sx += x;
        sy += y;
        ++n;
    }
    Vec2 Mean() const { return {float(sx / n), float(sy / n)}; }
};

namespace {

uint64_t VoxelKey(int i, int j) { return (uint64_t(uint32_t(j)) << 32) | uint32_t(i); }
int      VoxelI(uint64_t k) { return int32_t(uint32_t(k)); }
int      VoxelJ(uint64_t k) { return int32_t(uint32_t(k >> 32)); }

} // namespace

Canvas::Canvas(float width, float height, float voxelSize)
    : mVoxelSize(voxelSize), mVoxelsX(int(std::ceil(width / voxelSize))), mVoxelsY(int(std::ceil(height / voxelSize))),
      mTilesX((mVoxelsX + tiles::kSize - 1) / tiles::kSize), mTilesY((mVoxelsY + tiles::kSize - 1) / tiles::kSize),
      mInside(size_t(mTilesX) * mTilesY, 0)
{
}

bool Canvas::IsInside(int i, int j) const
{
    return InDomain(i, j) && tiles::Test(mInside, mTilesX, i, j);
}

bool Canvas::IsSurface(int i, int j) const
{
    auto it = mSurface.find(TileKey(tiles::Of(i), tiles::Of(j)));
    return it != mSurface.end() && (it->second.mask >> tiles::Bit(i, j) & 1);
}

int Canvas::AllocPoint(Vec2 p)
{
    int id;
    if (!mFreeIds.empty()) {
        id = mFreeIds.back();
        mFreeIds.pop_back();
    } else {
        id = (int)mPoints.size();
        mPoints.push_back({});
        mPointLabels.push_back(-1);
    }
    mPoints[id]      = p;
    mPointLabels[id] = -1;
    return id;
}

void Canvas::FreePoint(int id)
{
    mPoints[id]      = {-1.0f, -1.0f};
    mPointLabels[id] = -1;
    mFreeIds.push_back(id);
}

void Canvas::RasterizeShape(const std::vector<Vec2> &polygon)
{
    mSurface.clear();
    mSurfaceCount = 0;
    mPoints.clear();
    mPointLabels.clear();
    mFreeIds.clear();
    std::fill(mInside.begin(), mInside.end(), 0);

    // Surface: walk every segment in steps of a quarter voxel.
    const float  inv  = 1.0f / mVoxelSize;
    const float  step = 0.25f * mVoxelSize;
    VoxelSamples accum;
    for (size_t s = 0; s < polygon.size(); ++s) {
        Vec2  a = polygon[s], b = polygon[(s + 1) % polygon.size()];
        float len = std::hypot(b.x - a.x, b.y - a.y);
        int   n   = std::max(1, int(std::ceil(len / step)));
        for (int k = 0; k < n; ++k) { // b is the first sample of the next segment
            float t = float(k) / n;
            float x = a.x + t * (b.x - a.x), y = a.y + t * (b.y - a.y);
            int   i = int(std::floor(x * inv)), j = int(std::floor(y * inv));
            if (InDomain(i, j))
                accum[VoxelKey(i, j)].Add(x, y);
        }
    }

    // Assign point IDs in row-major tile order so the point array starts out
    // spatially coherent.
    std::vector<uint64_t> voxels;
    voxels.reserve(accum.size());
    for (const auto &entry : accum)
        voxels.push_back(entry.first);
    auto order = [](uint64_t k) {
        int i = VoxelI(k), j = VoxelJ(k);
        return std::tuple(tiles::Of(j), tiles::Of(i), tiles::Bit(i, j));
    };
    std::sort(voxels.begin(), voxels.end(), [&](uint64_t a, uint64_t b) { return order(a) < order(b); });
    for (uint64_t k : voxels) {
        int          i = VoxelI(k), j = VoxelJ(k), bit = tiles::Bit(i, j);
        SurfaceTile &tile = mSurface[TileKey(tiles::Of(i), tiles::Of(j))];
        tile.mask |= uint64_t(1) << bit;
        tile.points[bit] = accum[k].Mean();
        tile.ids[bit]    = AllocPoint(tile.points[bit]);
        ++mSurfaceCount;
    }

    // Occupancy: scanline fill through voxel centres (even-odd rule).
    std::vector<float> xs;
    for (int j = 0; j < mVoxelsY; ++j) {
        float y = (j + 0.5f) * mVoxelSize;
        xs.clear();
        for (size_t s = 0, t = polygon.size() - 1; s < polygon.size(); t = s++) {
            Vec2 a = polygon[s], b = polygon[t];
            if ((a.y > y) != (b.y > y))
                xs.push_back(a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y));
        }
        std::sort(xs.begin(), xs.end());
        for (size_t k = 0; k + 1 < xs.size(); k += 2) {
            int i0 = std::max(int(std::ceil(xs[k] * inv - 0.5f)), 0);
            int i1 = std::min(int(std::floor(xs[k + 1] * inv - 0.5f)), mVoxelsX - 1);
            for (int i = i0; i <= i1; ++i)
                mInside[size_t(tiles::Of(j)) * mTilesX + tiles::Of(i)] |= uint64_t(1) << tiles::Bit(i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// StampDisc: four stages, in this order.
// ---------------------------------------------------------------------------
Canvas::Edit Canvas::StampDisc(Vec2 c, float radius, bool inside)
{
    Edit        e;
    const float inv = 1.0f / mVoxelSize;
    VoxelRange  range{std::max(int(std::floor((c.x - radius) * inv)), 0),
                     std::max(int(std::floor((c.y - radius) * inv)), 0),
                     std::min(int(std::floor((c.x + radius) * inv)), mVoxelsX - 1),
                     std::min(int(std::floor((c.y + radius) * inv)), mVoxelsY - 1)};
    if (range.i0 > range.i1 || range.j0 > range.j1)
        return e;

    VoxelSamples rim = SampleRim(c, radius, inside); // before the occupancy changes
    DeleteSurfaceInDisc(c, radius, range, e);
    FillDisc(c, radius, range, inside, e);
    AddRimSurface(rim, e);

    e.tiles = CellRect{tiles::Of(range.i0), tiles::Of(range.j0), tiles::Of(range.i1) + 1,
                       tiles::Of(range.j1) + 1};
    return e;
}

// 1. Samples of the disc's rim that lie on the other side of the current
//    occupancy (inside the object when carving, outside when adding): the
//    new surface. Must run before FillDisc changes the occupancy.
Canvas::VoxelSamples Canvas::SampleRim(Vec2 c, float radius, bool inside) const
{
    const float  inv = 1.0f / mVoxelSize;
    VoxelSamples rim;
    int n = std::max(16, int(std::ceil(2.0f * 3.14159265f * radius / (0.25f * mVoxelSize))));
    for (int k = 0; k < n; ++k) {
        float a = 2.0f * 3.14159265f * k / n;
        float x = c.x + radius * std::cos(a), y = c.y + radius * std::sin(a);
        int   i = int(std::floor(x * inv)), j = int(std::floor(y * inv));
        if (InDomain(i, j) && IsInside(i, j) != inside)
            rim[VoxelKey(i, j)].Add(x, y);
    }
    return rim;
}

// 2. Delete the surface points strictly inside the disc.
void Canvas::DeleteSurfaceInDisc(Vec2 c, float radius, const VoxelRange &range, Edit &e)
{
    const float r2 = radius * radius;
    for (int ty = tiles::Of(range.j0); ty <= tiles::Of(range.j1); ++ty) {
        for (int tx = tiles::Of(range.i0); tx <= tiles::Of(range.i1); ++tx) {
            auto it = mSurface.find(TileKey(tx, ty));
            if (it == mSurface.end())
                continue;
            SurfaceTile &tile = it->second;
            for (uint64_t m = tile.mask; m; m &= m - 1) {
                int  bit = std::countr_zero(m);
                Vec2 p   = tile.points[bit];
                if ((p.x - c.x) * (p.x - c.x) + (p.y - c.y) * (p.y - c.y) >= r2)
                    continue;
                tile.mask &= ~(uint64_t(1) << bit);
                FreePoint(tile.ids[bit]);
                e.dirtyPoints.push_back(tile.ids[bit]);
                --mSurfaceCount;
                ++e.removed;
            }
            if (!tile.mask)
                mSurface.erase(it);
        }
    }
}

// 3. Set the occupancy of the voxel centres inside the disc.
void Canvas::FillDisc(Vec2 c, float radius, const VoxelRange &range, bool inside, Edit &e)
{
    const float r2 = radius * radius;
    for (int j = range.j0; j <= range.j1; ++j) {
        float dy = (j + 0.5f) * mVoxelSize - c.y;
        for (int i = range.i0; i <= range.i1; ++i) {
            float dx = (i + 0.5f) * mVoxelSize - c.x;
            if (dx * dx + dy * dy >= r2)
                continue;
            uint64_t &word = mInside[size_t(tiles::Of(j)) * mTilesX + tiles::Of(i)];
            uint64_t  bit  = uint64_t(1) << tiles::Bit(i, j);
            if (bool(word & bit) != inside) {
                word ^= bit;
                ++e.flipped;
            }
        }
    }
}

// 4. The rim samples become surface points, one per voxel. A voxel that
//    already has a point moves it (keeping its ID); others get a new ID.
void Canvas::AddRimSurface(const VoxelSamples &rim, Edit &e)
{
    for (const auto &[k, acc] : rim) {
        int          i = VoxelI(k), j = VoxelJ(k), bit = tiles::Bit(i, j);
        SurfaceTile &tile = mSurface[TileKey(tiles::Of(i), tiles::Of(j))];
        Vec2         p    = acc.Mean();
        if (tile.mask >> bit & 1) {
            mPoints[tile.ids[bit]] = p;
        } else {
            tile.mask |= uint64_t(1) << bit;
            tile.ids[bit] = AllocPoint(p);
            ++mSurfaceCount;
            ++e.added;
        }
        tile.points[bit] = p;
        e.dirtyPoints.push_back(tile.ids[bit]);
    }
}

} // namespace voromesh
