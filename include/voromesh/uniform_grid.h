#pragma once

// ---------------------------------------------------------------------------
// uniform_grid.h – k-nearest-neighbour queries over a set of generators.
//
// A UniformGrid bins a subset of points (given as indices into a position
// array) into square cells, by counting sort. It is rebuilt rather than
// updated: the optimiser rebuilds the grid of moving generators every
// iteration and the grid of frozen ones once per schedule, and Extract()
// rebuilds one over every generator. Search() can be called on several grids
// in turn to search their union (e.g. the active and frozen generators).
// ---------------------------------------------------------------------------
#include "voromesh/shape2d.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

namespace voromesh {

/// The K nearest points found so far, sorted by distance. Missing entries
/// have index -1.
template <int K>
struct Knn
{
    int   idx[K];
    float d2[K];

    Knn()
    {
        for (int k = 0; k < K; ++k) {
            idx[k] = -1;
            d2[k]  = FLT_MAX;
        }
    }
    float Worst() const { return d2[K - 1]; }
    void  Insert(int j, float dd)
    {
        if (dd >= d2[K - 1])
            return;
        int k = K - 1;
        while (k > 0 && d2[k - 1] > dd) {
            d2[k]  = d2[k - 1];
            idx[k] = idx[k - 1];
            --k;
        }
        d2[k]  = dd;
        idx[k] = j;
    }
};

class UniformGrid
{
public:
    /// Bins positions[i] for every i in `ids`, in square cells of `cellSize`
    /// over the bounding box of those points.
    void Build(const std::vector<int> &ids, const std::vector<Vec2> &positions, float cellSize);

    /// Adds the grid's points to `knn`. Searches square rings of cells outward
    /// until the K-th distance is within the distance from q to the edge of
    /// the searched block. The K-th distance only shrinks, so searching
    /// several grids in turn finds the K nearest of their union.
    template <int K>
    void Search(Vec2 q, Knn<K> &knn) const;

private:
    float             mX0 = 0, mY0 = 0, mCellSize = 1;
    int               mW = 0, mH = 0;
    std::vector<int>  mStart; // mW * mH + 1 offsets into mIdx / mPos
    std::vector<int>  mIdx;   // point index, in cell order
    std::vector<Vec2> mPos;   // its position, in cell order
    std::vector<int>  mCellOf, mCursor; // build scratch, kept to avoid reallocation
};

template <int K>
void UniformGrid::Search(Vec2 q, Knn<K> &knn) const
{
    if (mIdx.empty())
        return;
    const float cs = mCellSize;
    float gx1 = mX0 + mW * cs, gy1 = mY0 + mH * cs;
    float bx = std::max({mX0 - q.x, 0.0f, q.x - gx1}), by = std::max({mY0 - q.y, 0.0f, q.y - gy1});
    if (bx * bx + by * by >= knn.Worst())
        return; // the whole grid is farther than the current K-th neighbour

    float inv = 1.0f / cs;
    int   cx  = std::clamp(int(std::floor((q.x - mX0) * inv)), 0, mW - 1);
    int   cy  = std::clamp(int(std::floor((q.y - mY0) * inv)), 0, mH - 1);
    for (int ring = 0;; ++ring) {
        int x0 = cx - ring, x1 = cx + ring, y0 = cy - ring, y1 = cy + ring;
        for (int y = std::max(y0, 0); y <= std::min(y1, mH - 1); ++y) {
            // Interior rows of the ring only contribute their two end cells.
            int stride = (y == y0 || y == y1) ? 1 : std::max(x1 - x0, 1);
            for (int x = x0; x <= x1; x += stride) {
                if (x < 0 || x >= mW)
                    continue;
                int c = y * mW + x;
                for (int s = mStart[c]; s < mStart[c + 1]; ++s) {
                    float dx = mPos[s].x - q.x, dy = mPos[s].y - q.y;
                    knn.Insert(mIdx[s], dx * dx + dy * dy);
                }
            }
        }
        if (x0 <= 0 && y0 <= 0 && x1 >= mW - 1 && y1 >= mH - 1)
            break;
        float safe = std::min(std::min(q.x - (mX0 + x0 * cs), (mX0 + (x1 + 1) * cs) - q.x),
                              std::min(q.y - (mY0 + y0 * cs), (mY0 + (y1 + 1) * cs) - q.y));
        safe = std::max(safe, 0.0f);
        if (knn.Worst() <= safe * safe)
            break;
    }
}

} // namespace voromesh
