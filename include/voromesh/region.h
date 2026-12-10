#pragma once

// ---------------------------------------------------------------------------
// region.h – where a local edit happens.
//
// A brush stamp changes the canvas inside a disc, and each later stage looks
// a little farther than the one before (see reach:: in tuning.h).
// EditRegion is one stamp's footprint as each stage sees it. DirtyRegion is
// the set of boxes that changed since the last extraction.
// ---------------------------------------------------------------------------
#include "grid/cell_rect.h"
#include "voromesh/shape2d.h"
#include "voromesh/tuning.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace voromesh {

/// Closed axis-aligned box [x0, x1] x [y0, y1] in world units.
struct Box
{
    float x0 = 0.0f, y0 = 0.0f, x1 = -1.0f, y1 = -1.0f; // default: empty

    static Box Around(Vec2 c, float r) { return {c.x - r, c.y - r, c.x + r, c.y + r}; }

    bool Empty() const { return x0 > x1 || y0 > y1; }
    bool Contains(Vec2 p) const { return p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1; }
    bool Overlaps(const Box &b) const { return x0 <= b.x1 && b.x0 <= x1 && y0 <= b.y1 && b.y0 <= y1; }
    Box  Expanded(float d) const { return {x0 - d, y0 - d, x1 + d, y1 + d}; }
    /// Smallest box holding both (either may be empty).
    Box Union(const Box &b) const
    {
        if (Empty())
            return b;
        if (b.Empty())
            return *this;
        return {std::min(x0, b.x0), std::min(y0, b.y0), std::max(x1, b.x1), std::max(y1, b.y1)};
    }
};

/// Half-open rectangle of grid cells: Poisson cells (whose row-major index is
/// the cell index) or canvas occupancy tiles. Shared with the Poisson samplers.
using CellRect = grid::CellRect;

/// The cells of a w x h grid with square cells of `cellSize` that overlap `b`.
inline CellRect CellsCovering(const Box &b, float cellSize, int w, int h)
{
    return CellRect{int(std::floor(b.x0 / cellSize)), int(std::floor(b.y0 / cellSize)),
                    int(std::ceil(b.x1 / cellSize)), int(std::ceil(b.y1 / cellSize))}
        .Clamped(w, h);
}

/// The world box that cells of `cellSize` cover.
inline Box CellsBox(const CellRect &r, float cellSize)
{
    return {r.x0 * cellSize, r.y0 * cellSize, r.x1 * cellSize, r.y1 * cellSize};
}

/// One brush stamp's footprint, as each stage sees it.
struct EditRegion
{
    Box      disc;  // bounding box of the stamped disc (the canvas edit)
    CellRect tiles; // canvas occupancy tiles the stamp rewrote
    CellRect cells; // Poisson cells re-darted, whose generators are optimised
};

/// The parts of the domain that changed since the last extraction, as a small
/// set of boxes. Overlapping boxes are merged, so edits far apart stay
/// separate and the region between them is not re-processed. Above
/// tuning::kMaxDirtyBoxes boxes, everything collapses into one bounding box.
class DirtyRegion
{
public:
    void Add(Box b)
    {
        if (b.Empty())
            return;
        // Absorb every box b overlaps; the union can reach further boxes.
        for (bool merged = true; merged;) {
            merged = false;
            for (size_t k = 0; k < mBoxes.size(); ++k)
                if (mBoxes[k].Overlaps(b)) {
                    b = b.Union(mBoxes[k]);
                    mBoxes[k] = mBoxes.back();
                    mBoxes.pop_back();
                    merged = true;
                    break;
                }
        }
        mBoxes.push_back(b);
        if (mBoxes.size() > tuning::kMaxDirtyBoxes) {
            Box all;
            for (const Box &k : mBoxes)
                all = all.Union(k);
            mBoxes.assign(1, all);
        }
    }

    void Clear() { mBoxes.clear(); }
    bool Empty() const { return mBoxes.empty(); }
    bool Contains(Vec2 p) const
    {
        for (const Box &b : mBoxes)
            if (b.Contains(p))
                return true;
        return false;
    }
    /// Every box grown by d (not re-merged; Contains does not need it).
    DirtyRegion Expanded(float d) const
    {
        DirtyRegion r;
        for (const Box &b : mBoxes)
            r.mBoxes.push_back(b.Expanded(d));
        return r;
    }
    const std::vector<Box> &Boxes() const { return mBoxes; }

private:
    std::vector<Box> mBoxes;
};

} // namespace voromesh
