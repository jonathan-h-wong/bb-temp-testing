#pragma once

// ---------------------------------------------------------------------------
// tuning.h – every compile-time constant of the library, with the reason for
// its value. Runtime settings (iterations, learning rate, ...) are in
// OptimizerParams instead.
//
// Distances are in generator spacings (the Poisson radius), because each one
// exists because of how far a Voronoi cell's neighbours can be.
// ---------------------------------------------------------------------------
#include <cstddef>

namespace voromesh {

/// How far each stage of a local edit reaches beyond the change it follows,
/// in generator spacings. Each stage looks farther than the one before:
///
///   brush disc     the canvas edit: surface points and occupancy voxels
///   + kResample    generators re-darted and re-optimised (Poisson cells)
///   + kTargets     surface points that pull on those generators (the loss)
///   + kExtract     cells re-clipped and surface points re-owned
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

namespace tuning {

// ---- VoroLoss ----------------------------------------------------------------
/// Generators a target point searches for its closest bisector (paper: 16 in 3D).
inline constexpr int kLossK = 12;

// ---- Extraction --------------------------------------------------------------
/// Neighbours clipped per cell before falling back to brute force. Enough to
/// certify almost every cell of a Poisson set; unsafeCells counts the rest.
inline constexpr int kCellK = 32;
/// Vertex budget of one cell polygon; overflowCells counts cells beyond it
/// (should stay 0: a Poisson cell has about six).
inline constexpr int kMaxCellVerts = 24;

// ---- Spatial grids -------------------------------------------------------------
/// kNN grid cell size in generator spacings. Ring search pays per cell
/// visited, so cells holding a few generators each beat one-generator cells.
inline constexpr float kGridCellScale = 2.0f;

// ---- Parallel grain ------------------------------------------------------------
// Chunking depends only on the work size, never on the thread count, so
// results are identical for any executor.

/// A loss chunk holds at least this many targets (~6 sampled, a few us) ...
inline constexpr size_t kMinTargetsPerChunk = 32;
/// ... and there are at most this many, since each adds a gradient buffer to
/// the serial reduction at the end of every iteration.
inline constexpr size_t kMaxLossChunks = 32;
/// Cells to classify and maybe clip, or surface points to re-own, per
/// extraction task.
inline constexpr size_t kCellsPerExtractTask = 64;
/// Shell cells per union-find task in ComponentTracker.
inline constexpr size_t kShellCellsPerTask = 64;

// ---- Dirty tracking ------------------------------------------------------------
/// A DirtyRegion collapses into one bounding box above this many boxes, so
/// checking a point against it stays cheap.
inline constexpr size_t kMaxDirtyBoxes = 16;

} // namespace tuning

} // namespace voromesh
