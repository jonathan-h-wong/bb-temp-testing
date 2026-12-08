#pragma once

// ---------------------------------------------------------------------------
// region.h – where a local edit happens, and how far each stage reaches.
//
// A brush stamp changes the canvas inside a disc. Each later stage has to
// look a little farther than the stage before it, because what it computes
// depends on its neighbours:
//
//   disc          the canvas edit: surface points and occupancy voxels
//   + kResample   generators re-darted and re-optimised (Poisson cells)
//   + kTargets    surface points that pull on those generators (the loss)
//   + kExtract    cells re-clipped and surface-point owners re-assigned
//
// The reaches are in generator spacings (the Poisson radius), since every
// one of them exists because of how far a Voronoi cell's neighbours can be.
// EditRegion is one stamp's footprint as each stage sees it. DirtyRegion is
// the set of boxes that changed since the last extraction.
// ---------------------------------------------------------------------------
#include "voromesh/shape2d.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace voromesh {

/// Reach of each stage beyond the change it follows, in generator spacings.
namespace reach {

/// Generators re-darted and optimised beyond the brush disc.
inline constexpr float kResample = 2.0f;
/// Surface points beyond the optimised generators that still enter the loss:
/// a target's nearest generators can sit about this far away.
inline constexpr float kTargets = 2.0f;
/// Half-width of the canvas window that decides whether a cell is deep (all
/// inside or all outside, no polygon) or in the surface band (clipped).
inline constexpr float kBand = 2.0f;
/// Cells re-clipped (and surface points re-owned) beyond a change. A cell only
/// depends on generators within about one spacing, plus the kBand window of
/// the deep/band test, so four spacings is conservative.
inline constexpr float kExtract = 4.0f;

} // namespace reach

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

/// Half-open rectangle [x0, x1) x [y0, y1) of grid cells: Poisson cells (one
/// generator slot each) or canvas occupancy tiles.
struct CellRect
{
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;

    /// The cells of a w x h grid with cells of `cellSize` that overlap `b`.
    static CellRect Covering(const Box &b, float cellSize, int w, int h)
    {
        return CellRect{int(std::floor(b.x0 / cellSize)), int(std::floor(b.y0 / cellSize)),
                        int(std::ceil(b.x1 / cellSize)), int(std::ceil(b.y1 / cellSize))}
            .Clamped(w, h);
    }

    bool     Empty() const { return x0 >= x1 || y0 >= y1; }
    int      Count() const { return Empty() ? 0 : (x1 - x0) * (y1 - y0); }
    bool     Contains(int x, int y) const { return x >= x0 && x < x1 && y >= y0 && y < y1; }
    CellRect Clamped(int w, int h) const
    {
        return {std::max(x0, 0), std::max(y0, 0), std::min(x1, w), std::min(y1, h)};
    }
    /// The world box these cells cover.
    Box ToBox(float cellSize) const
    {
        return {x0 * cellSize, y0 * cellSize, x1 * cellSize, y1 * cellSize};
    }
};

/// One brush stamp's footprint, as each stage sees it.
struct EditRegion
{
    Box      disc;  // bounding box of the stamped disc (the canvas edit)
    CellRect tiles; // canvas occupancy tiles the stamp rewrote
    CellRect cells; // Poisson cells re-darted = generator slots optimised
};

/// The parts of the domain that changed since the last extraction, as a small
/// set of boxes. Overlapping boxes are merged, so edits far apart stay
/// separate and the region between them is not re-processed.
class DirtyRegion
{
public:
    /// Above this many boxes, everything collapses into one bounding box.
    static constexpr size_t kMaxBoxes = 16;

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
        if (mBoxes.size() > kMaxBoxes) {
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
