#pragma once

// ---------------------------------------------------------------------------
// diagnostics.h – checks and reports on an Editor's state, shared by the
// demo's scripted mode and the tests.
// ---------------------------------------------------------------------------
#include "editor.h"

#include <cstdint>
#include <vector>

namespace demo {

/// Geometric accuracy of the extracted boundary against the canvas surface:
/// surface point -> nearest boundary edge, and boundary vertex -> nearest point.
struct Accuracy
{
    float meanToMesh = 0, maxToMesh = 0, meanToTargets = 0, maxToTargets = 0;
};
Accuracy MeasureAccuracy(const voromesh::VoroMesh2D &mesh, const std::vector<Vec2> &targets);

/// Cross-check against the canvas: 4-connected components of the inside
/// voxels. Every cell of a mesh component must sit in one canvas component,
/// and no two mesh components may share one. Canvas components the mesh
/// misses entirely (features thinner than the generator spacing) are counted,
/// not errors. Prints a summary line; returns whether they are consistent.
bool VerifyComponents(const Editor &editor);

/// Split pieces inherit the parent's velocity field; merging them back must
/// return the parent's motion (about the pieces' combined centre of mass).
/// Returns the largest error over the split events of the last update.
float CheckSplitKinematics(const voromesh::ComponentTracker &tr);

/// Order-sensitive hash of every label, to compare runs (e.g. with different
/// thread counts, or before and after a refactor).
uint32_t LabelChecksum(const Editor &editor);

/// Prints the mesh, accuracy and components of `editor` under `label`.
void PrintMesh(const char *label, Editor &editor);
/// Prints the component events of the last update, except plain shape
/// changes (counted).
void PrintEvents(const voromesh::ComponentTracker &tr);
/// Prints one stamp's counts and timings.
void PrintEdit(const char *what, Vec2 c, const EditTiming &t, int iterations);

/// Timing statistics over many stamps.
struct EditStats
{
    std::vector<EditTiming> edits;

    void Print() const;
};

} // namespace demo
