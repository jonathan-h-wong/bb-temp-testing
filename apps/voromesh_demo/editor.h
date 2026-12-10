#pragma once

// ---------------------------------------------------------------------------
// editor.h – the demo's model: canvas + Poisson sampler + optimiser +
// component tracker, and the local pipeline each brush stamp runs.
//
//   * Canvas: the surface points (sparse 8x8 tiles) and the inside/outside
//     occupancy (dense bitmask). Starts as a heart.
//   * Targets: the canvas surface points, by point ID.
//   * Generators: Poisson disk samples, one per Poisson grid cell (cell
//     index). The Poisson radius is deliberately much coarser than the
//     canvas: the Voronoi mesh is a lightweight physics proxy.
//
// Each brush stamp (Stamp) runs the whole local pipeline:
//   1. Canvas: the disc interior becomes outside (carve) or inside (add),
//      surface points inside the disc are deleted, and the disc rim becomes
//      surface where it lay on the other side (inside the object when carving).
//   2. Copy the changed points and occupancy tiles to the optimiser.
//   3. Poisson-resample the cells within reach of the disc (the cells outside
//      keep their optimised generators).
//   4. Re-optimise only those generators.
//   5. Extract.
//   6. Connected components: persistent IDs on the shell cells and the canvas
//      surface points, with Created / Split / Merged / Destroyed events.
// ---------------------------------------------------------------------------
#include "poisson/poisson_disk_cpu.h"
#include "voromesh/canvas.h"
#include "voromesh/components.h"
#include "voromesh/region.h"
#include "voromesh/voro_optimizer.h"

#include <chrono>
#include <memory>
#include <vector>

namespace demo {

using voromesh::Vec2;
using Clock = std::chrono::steady_clock;

/// The domain is [0, kDomain]^2 world units.
inline constexpr float kDomain = 1024.0f;

inline double Ms(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

/// Where one stamp's time went, and what it touched.
struct EditTiming
{
    double canvasMs = 0, inputsMs = 0, poissonMs = 0, optimizeMs = 0, extractMs = 0, componentsMs = 0, totalMs = 0;
    float  poissonInnerMs = 0, optimizeInnerMs = 0;    // as reported by the sampler / optimiser
    float  cellsMs = 0, ownersMs = 0, assemblyMs = 0;  // extraction split, as reported by the optimiser
    float  unionFindMs = 0;                            // as reported by the tracker
    int    removed = 0, added = 0;                     // surface points
    int    cells = 0, clipped = 0;                     // Poisson cells resampled, Voronoi cells clipped
    int    labelUploads = 0;                           // surface points whose component label changed
};

class Editor
{
public:
    Editor(float radius, float voxel, const voromesh::OptimizerParams &params);

    /// Back to the heart: full rasterization, fresh Poisson seeds, global
    /// optimisation. Returns the optimisation time in ms.
    float Reset(unsigned seed);

    /// Replaces the generators with a fresh Poisson set of spacing `radius`
    /// over the current canvas (edits are kept), optimised globally. A
    /// smaller radius gives finer Voronoi cells, so narrower cuts and features
    /// survive; the cost of every stage grows about as 1 / radius^2.
    /// Component IDs carry over by region. Returns the optimisation time in ms.
    float Regrid(float radius, unsigned seed);

    /// One brush stamp through the whole local pipeline. Returns false (and
    /// does nothing else) if the stamp did not change the canvas. `region`
    /// receives the stamp's footprint at each stage.
    bool Stamp(Vec2 c, float brush, bool add, EditTiming &t, voromesh::EditRegion &region);

    /// The live surface points (free IDs skipped).
    std::vector<Vec2> SurfacePoints() const;

    const voromesh::Canvas           &Canvas() const { return mCanvas; }
    const voromesh::VoroMesh2D       &Mesh() const { return mMesh; }
    const voromesh::ComponentTracker &Tracker() const { return mTracker; }
    voromesh::VoroOptimizer          &Optimizer() { return mOpt; }
    const poisson::CpuSampler        &Sampler() const { return *mSampler; }
    float                             Radius() const { return mRadius; }
    int                               LocalIterations() const { return mLocalIterations; }
    void                              SetLocalIterations(int n) { mLocalIterations = n; }
    void                              SetExecutor(voromesh::Executor *exec);

private:
    /// The sampler's cells, which are the generators by cell index.
    const Vec2 *Generators() const;

    /// Copies the whole canvas into the optimiser, seeds a fresh Poisson set,
    /// optimises it globally and extracts. Returns the optimisation time in ms.
    float Reseed(unsigned seed);

    /// Components of the new mesh, then the surface points' labels into the
    /// canvas. Returns how many changed: the splat buffer entries to re-upload.
    int UpdateComponents();

    float                                mRadius;
    int                                  mLocalIterations; // optimisation steps per stamp
    voromesh::Canvas                     mCanvas;
    voromesh::VoroOptimizer              mOpt;
    voromesh::ComponentTracker           mTracker;
    std::unique_ptr<poisson::CpuSampler> mSampler;
    voromesh::VoroMesh2D                 mMesh;
};

} // namespace demo
