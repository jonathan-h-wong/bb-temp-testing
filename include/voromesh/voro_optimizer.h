#pragma once

// ---------------------------------------------------------------------------
// voro_optimizer.h – 2D VoroMesh (Maruani et al., ICCV 2023) for local edits.
//
// A shape is represented by Voronoi generators with a binary occupancy; its
// boundary is the set of Voronoi edges between cells of opposite occupancy,
// which is watertight by construction. Generator positions are fitted to a
// target point cloud by minimising VoroLoss: for each target point p with
// nearest generator c0, the squared distance to the closest bisector of
// (c0, cj) over its k nearest generators cj,
//
//     d_j = <p - c0, cj - c0> / |cj - c0| - |cj - c0| / 2,   L(p) = min_j d_j^2,
//
// averaged over a random subset of the targets each iteration and minimised
// with Adam + MultiStepLR (the reference single_voromesh.py settings).
// Occupancy is set afterwards from each cell's centroid, as in the paper.
//
// Indices. Two kinds of index run through the library:
//   * Cell index: one per cell of the Poisson sampler's grid, row-major
//     (gridW x gridH). Cell index i names the Poisson cell, the generator
//     dart-thrown into it (x < 0 if the cell is empty), and that generator's
//     Voronoi cell. A generator may drift out of its Poisson cell while it is
//     optimised; its index never changes. A local Poisson resample is a
//     CellRect of indices.
//   * Point ID: a canvas surface point's persistent ID (see Canvas). The
//     optimiser's targets are those points under the same IDs (x < 0 marks a
//     free ID).
// The optimiser keeps its own copies of the targets and the canvas occupancy;
// Update*() refresh parts of them.
//
// Organised for small local edits (the reaches are in tuning.h):
//   * BeginSchedule() restricts optimisation to a rectangle of cells (the
//     rest stay frozen) and collects the targets within reach::kTargets of
//     it; an iteration only visits those. Frozen generators are binned into a
//     kNN grid once per schedule; only the active ones are re-binned each
//     iteration.
//   * Every Update*() and BeginSchedule() adds the area it touched to a
//     DirtyRegion. Extract() keeps every cell polygon between calls and only
//     re-clips the cells within reach::kExtract of those boxes, then clears
//     them.
//   * Extract() only clips the surface band. A generator whose surroundings
//     (reach::kBand around it) are uniformly inside or outside on the canvas
//     is "deep": its cell lies on one side of the surface, so it takes that
//     label and gets no polygon. Every clipped polygon then checks its
//     neighbours; a deep neighbour with the opposite label touches the
//     surface after all and is clipped too, so the boundary stays exact.
//   * With an Executor (parallel.h), each iteration's loss/gradient pass and
//     the band classification + clipping of Extract() run as fixed-size
//     chunks on it. Each loss chunk accumulates its own gradients; chunks are
//     summed in order, so results do not depend on the thread count.
//
// The implementation is split by responsibility:
//   voro_optimizer_inputs.cpp    targets, occupancy and generators coming in
//   voro_optimizer_schedule.cpp  VoroLoss, its gradient, and Adam
//   voro_optimizer_extract.cpp   cell clipping, owners, and the boundary mesh
// ---------------------------------------------------------------------------
#include "voromesh/parallel.h"
#include "voromesh/region.h"
#include "voromesh/shape2d.h"
#include "voromesh/tuning.h"
#include "voromesh/uniform_grid.h"

#include <array>
#include <cstdint>
#include <vector>

namespace voromesh {

struct OptimizerParams
{
    int                iterations      = 400;  // paper: 400 epochs
    int                localIterations = 100;  // after a local edit; milestones are scaled to fit
    float              lrPerSpacing    = 0.09f; // Adam lr in units of the seed radius. The paper's
                                                // 5e-3 on a 2/31 grid spacing is ~0.08 spacings.
    float              sampleFraction  = 0.2f;  // paper: random_mask
    float              gamma           = 0.5f;  // MultiStepLR decay
    std::array<int, 4> milestones      = {80, 150, 200, 250}; // for `iterations` steps
    unsigned           seed            = 1;     // target subsampling
};

struct VoroMesh2D
{
    // Voronoi cells clipped to the domain, indexed by cell index. Empty cells
    // (x < 0) have no polygon, and neither do cells outside the surface band,
    // whose occupancy comes from the canvas.
    std::vector<Vec2>    generators;
    std::vector<uint8_t> inside;    // occupancy: cell centroid inside the canvas shape
    std::vector<uint8_t> shell;     // inside cells with an edge on the boundary (the collision shell)
    std::vector<int>     cellStart; // CSR offsets into cellVerts, size generators + 1
    std::vector<Vec2>    cellVerts;
    std::vector<int>     cellNeighbors; // parallel to cellVerts: label of edge v[k] -> v[k+1],
                                        // the neighbouring cell index or -1..-4 for the domain box

    // Boundary mesh: Voronoi edges between cells of opposite occupancy. Vertices
    // are shared by key (the generator triple they are equidistant to), so the
    // connectivity is exact, not welded by distance. Outer loops have positive
    // signed area in world coordinates (clockwise on screen, since y points
    // down) and holes negative.
    std::vector<Vec2>               vertices;
    std::vector<std::array<int, 2>> edges;
    std::vector<int>                edgeCell; // per edge: the inside (shell) cell it bounds
    std::vector<int>                edgeLoop; // per edge: its loop, or -1 if not watertight

    // Per point ID: the inside cell that owns the surface point (its nearest
    // generator if inside, else the inside neighbour whose bisector is closest),
    // or -1 for free IDs and points with no inside cell nearby.
    std::vector<int> pointOwner;

    bool  watertight    = false; // every boundary vertex has exactly one in- and one out-edge
    int   loops         = 0;     // closed boundary curves
    int   unsafeCells   = 0;     // cells whose kNN clip could not be certified (brute-force fallback)
    int   overflowCells = 0;     // cells that exceeded the fixed vertex budget (should stay 0)
    int   clippedCells  = 0;     // cells (re)computed by this extraction
    int   bandCells     = 0;     // cells with a polygon
    int   shellCells    = 0;
    int   promotedCells = 0;     // band cells found by the neighbour-label check, not the canvas test
    float cellsMs       = 0.0f;  // classification + cell clipping + occupancy
    float ownersMs      = 0.0f;  // point owners near the changes
    float assemblyMs    = 0.0f;  // CSR cells + boundary assembly
};

class VoroOptimizer
{
public:
    /// Domain is [0,width] x [0,height]. `spacing` is the expected generator
    /// spacing (the Poisson radius): it sizes the kNN grids, the reaches and
    /// the lr.
    VoroOptimizer(float width, float height, float spacing, const OptimizerParams &params = {});

    /// Runs the parallel loops on `exec` (not owned; nullptr = serial). It is
    /// only used inside Step(), Optimize() and Extract().
    void      SetExecutor(Executor *exec) { mExec = exec; }
    Executor *GetExecutor() const { return mExec; }

    // ---- Targets: the surface points the boundary should pass through --------
    /// Copies every point, indexed by point ID.
    void SetTargets(const std::vector<Vec2> &points);
    /// Copies points[id] for every id in `dirtyIds` (grows the target array if
    /// needed) and marks the points' new positions dirty.
    void UpdateTargets(const std::vector<int> &dirtyIds, const std::vector<Vec2> &points);

    // ---- Occupancy: dense row-major 8x8-voxel tile masks (see tiles.h) -------
    void SetOccupancy(const std::vector<uint64_t> &masks, int tilesX, int tilesY, float voxelSize);
    /// Copies the tiles in `tiles` of `masks` and marks them dirty.
    void UpdateOccupancy(const std::vector<uint64_t> &masks, const CellRect &tiles);

    // ---- Generators: one per cell index, gridW x gridH row-major -------------
    /// Copies every generator and begins a global schedule of `iterations`
    /// steps. `gridCellSize` is the world size of one Poisson grid cell.
    void SetGenerators(const Vec2 *generators, int gridW, int gridH, float gridCellSize);
    /// Copies the generators in `cells` of the full row-major `generators`
    /// and marks them dirty.
    void UpdateGenerators(const Vec2 *generators, const CellRect &cells);

    // ---- Optimisation ----------------------------------------------------------
    /// Restarts Adam and the lr schedule, with the milestones scaled to
    /// `iterations` steps. Only generators whose cell lies in `cells` move;
    /// targets farther than reach::kTargets outside that rectangle are ignored.
    void BeginSchedule(int iterations, const CellRect &cells);
    void BeginSchedule(int iterations) { BeginSchedule(iterations, CellRect{0, 0, mGridW, mGridH}); }

    /// Runs `iterations` steps of the current schedule. Returns CPU time in ms.
    float Step(int iterations);
    /// Runs the remaining steps of the current schedule.
    float Optimize() { return Step(mScheduleLength - mIteration); }

    /// Mean VoroLoss over the subsampled targets of the last step.
    float LastBatchLoss() const { return mLastBatchLoss; }
    /// Mean VoroLoss over all targets for the current generators.
    float EvaluateLoss();

    // ---- Extraction ------------------------------------------------------------
    /// Re-clips only the cells near changes since the last call (all cells the
    /// first time, or after SetGenerators / SetOccupancy), and re-assigns the
    /// owners of the surface points near them.
    VoroMesh2D Extract();

    /// What changed since the last Extract().
    const DirtyRegion &Dirty() const { return mDirty; }

    int                    Iteration() const { return mIteration; }
    int                    ScheduleLength() const { return mScheduleLength; }
    int                    NumCells() const { return mGridW * mGridH; }
    const OptimizerParams &Params() const { return mParams; }

private:
    // A clipped Voronoi cell, kept between extractions.
    struct Cell
    {
        int     n      = 0;
        uint8_t inside = 0;
        uint8_t band   = 0; // has a polygon
        Vec2    v[tuning::kMaxCellVerts];
        int     e[tuning::kMaxCellVerts]; // label of edge v[k] -> v[k+1]: neighbour cell, or -1..-4 for the box
    };

    // ---- voro_optimizer_inputs.cpp -------------------------------------------
    void UpdateTileClass(const CellRect &tiles);
    bool Occupied(Vec2 p) const;
    int  Classify(Vec2 g) const; // 0 deep outside, 1 deep inside, -1 surface band

    // ---- voro_optimizer_schedule.cpp -----------------------------------------
    void BeginIteration();
    void FinishIteration();
    void LossChunk(int chunk, int iteration);

    // ---- voro_optimizer_extract.cpp ------------------------------------------
    void BinLiveGenerators(); // mLiveCells and mAllGrid from the current generators
    void ClipCell(int i, int &unsafe, int &overflow);
    int  OwnerOf(Vec2 p) const;
    void Assemble(VoroMesh2D &mesh) const;

    float           mWidth, mHeight, mSpacing;
    OptimizerParams mParams;
    Executor       *mExec = nullptr;

    // Inputs
    std::vector<Vec2>     mTargets;   // per point ID
    std::vector<uint64_t> mOccupancy; // per canvas tile
    std::vector<uint8_t>  mTileClass; // per canvas tile: 0 all outside, 1 all inside, 2 mixed
    int                   mTilesX = 0, mTilesY = 0;
    float                 mInvVoxel = 0.0f, mVoxelSize = 1.0f;
    int                   mGridW = 0, mGridH = 0; // Poisson grid: the cell indices
    float                 mGridCellSize = 1.0f;
    std::vector<Vec2>     mGenerators;           // per cell index
    std::vector<Vec2>     mAdamM, mAdamV;        // per cell index: Adam moments

    // Current schedule
    int              mIteration = 0, mScheduleLength = 0;
    float            mLr = 0.0f;
    int              mMilestones[4] = {};
    std::vector<int> mActiveIndex;   // per cell index: index into mActiveCells, -1 if frozen
    std::vector<int> mActiveCells;   // live cells whose generators move
    std::vector<int> mActiveTargets; // point IDs near the active rectangle
    UniformGrid      mFrozenGrid, mActiveGrid;
    float            mLastBatchLoss = 0.0f;

    // Loss chunks: chunk c covers mActiveTargets[c * mTargetsPerChunk, ...).
    size_t             mTargetsPerChunk = 1;
    std::vector<Vec2>  mChunkGrad; // numChunks x mActiveCells.size()
    std::vector<float> mChunkLoss;
    std::vector<int>   mChunkCount;

    // Persistent extraction state
    std::vector<Cell> mCells;      // per cell index
    std::vector<int>  mPointOwner; // per point ID
    std::vector<int>  mLiveCells;  // scratch: cells with a generator
    UniformGrid       mAllGrid;    // every live generator
    bool              mCellsValid  = false; // false: Extract() clips every cell
    bool              mOwnersValid = false; // false: Extract() re-owns every point
    DirtyRegion       mDirty;               // changed since the last Extract()
};

} // namespace voromesh
