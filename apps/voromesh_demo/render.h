#pragma once

// ---------------------------------------------------------------------------
// render.h – legacy-GL drawing of an Editor's state.
//
// Drawn: the interior bounded by the Voronoi boundary (stencil fill, so holes
// work), the shell cells (inside cells on the boundary: the future convex
// collision pieces) and their generators, the surface-band cell edges, the
// boundary itself, and the canvas surface points. With component colouring,
// each component gets a colour from its ID and a centre-of-mass marker, and
// unlabelled surface points are grey. Recently re-optimised regions flash.
// ---------------------------------------------------------------------------
#include "editor.h"

#include <array>
#include <string>
#include <vector>

namespace demo {

struct ViewOptions
{
    bool fill       = true; // interior + shell cells
    bool edges      = true; // surface-band cell edges
    bool generators = true; // shell cell generators
    bool surface    = true; // canvas surface points
    bool components = true; // colour by component
};

class Renderer
{
public:
    /// `radius` (the Poisson radius) sizes the generator points.
    explicit Renderer(float radius) : mRadius(radius) {}

    /// Rebuilds the geometry from the editor; call whenever the mesh changes.
    void Rebuild(const Editor &editor);
    /// Highlights a re-optimised region for a moment.
    void Flash(const voromesh::Box &box);

    /// Draws a frame into the current GL context, advancing the flashes by
    /// `dt` seconds. With a cursor, also draws the brush outline (green when
    /// `addHint`).
    void Draw(int fbW, int fbH, float dt, const ViewOptions &view, const Vec2 *cursor, float brush, bool addHint);

private:
    struct Batch // everything that belongs to one component
    {
        int                  id;
        std::array<float, 3> rgb;
        Vec2                 com;
        std::vector<float>   interiorFan, shellTris, generators, surface;
    };
    struct FlashRect
    {
        voromesh::Box box;
        float         age;
    };

    float                  mRadius;
    std::vector<Batch>     mBatches;
    std::vector<float>     mCellLines, mBoundaryLines, mUnlabelled;
    std::vector<FlashRect> mFlashes;
};

/// Saves the current back buffer as a PNG.
bool SavePng(const std::string &path, int w, int h);

} // namespace demo
