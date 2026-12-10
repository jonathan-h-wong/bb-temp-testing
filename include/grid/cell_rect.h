#pragma once

// ---------------------------------------------------------------------------
// cell_rect.h – a rectangle of cells in a row-major grid.
//
// Shared by the Poisson samplers (a rectangle of Poisson cells to resample)
// and voromesh (those same cells as generator indices, or canvas occupancy
// tiles), so it depends on neither. C++17, since CUDA code includes it.
// ---------------------------------------------------------------------------
#include <algorithm>

namespace grid {

/// Half-open rectangle [x0, x1) x [y0, y1) of grid cells.
struct CellRect
{
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;

    bool     Empty() const { return x0 >= x1 || y0 >= y1; }
    int      Count() const { return Empty() ? 0 : (x1 - x0) * (y1 - y0); }
    bool     Contains(int x, int y) const { return x >= x0 && x < x1 && y >= y0 && y < y1; }
    /// Clipped to a w x h grid.
    CellRect Clamped(int w, int h) const
    {
        return {std::max(x0, 0), std::max(y0, 0), std::min(x1, w), std::min(y1, h)};
    }
};

} // namespace grid
