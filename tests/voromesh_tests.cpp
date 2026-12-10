// ---------------------------------------------------------------------------
// voromesh_tests – headless checks of the voromesh library and the demo's
// edit pipeline. Run with ctest, or directly; exits non-zero on failure.
//
//   region          Box / CellRect / DirtyRegion behaviour
//   scripted edits  the demo's --shot sequence (script.h), serial and on a
//                   Jolt job pool: components consistent with the canvas
//                   after every drag, a watertight boundary, split
//                   kinematics, and golden label checksums
//   batched edits   two far-apart edits before one Extract(): the
//                   incremental result matches a from-scratch extraction
//   regrid          re-meshing the edited shape at another Poisson radius
//                   keeps the edits and the component IDs
//   thin cut        a cut narrower than the default spacing separates the
//                   pieces once the generators are fine enough
//
// The golden checksums pin the exact output of the default settings. They
// are what makes a refactor safe to check: if one changes when behaviour was
// not meant to, something changed by accident. When behaviour changes on
// purpose, update them from the demo's --shot output ("checksum ...").
// ---------------------------------------------------------------------------
#include "voromesh_demo/diagnostics.h"
#include "voromesh_demo/editor.h"
#include "voromesh_demo/script.h"

#include "poisson/poisson_disk_cpu.h"
#include "voromesh/canvas.h"
#include "voromesh/jolt_executor.h"
#include "voromesh/region.h"
#include "voromesh/voro_optimizer.h"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/RegisterTypes.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

namespace {

using namespace voromesh;
using demo::Editor;

int gFailures = 0;

// Variadic, so brace initialisers like {50, 0} inside the condition work.
#define CHECK(...)                                                                                                     \
    do {                                                                                                               \
        if (!(__VA_ARGS__)) {                                                                                          \
            std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__);                                    \
            ++gFailures;                                                                                               \
        }                                                                                                              \
    } while (0)

// Label checksums after each scripted drag, at the demo's default settings
// (radius 24, raster 1024, 100 local iterations, seed 1).
constexpr uint32_t kGoldenChecksums[] = {0xc593beea, 0xdb9eeb55, 0x1acd6ade, 0x96c9550c,
                                         0x6f07c3ac, 0x322e5099, 0x74ad9564};

// ---------------------------------------------------------------------------
void TestRegion()
{
    std::printf("region\n");

    Box a = Box::Around({10, 10}, 2);
    CHECK(a.Contains({12, 12}) && !a.Contains({12.5f, 10}));
    CHECK(Box{}.Empty() && !a.Empty());
    CHECK(Box{}.Union(a).x0 == a.x0 && a.Union(Box{}).x1 == a.x1);

    CellRect c = CellsCovering({-5, -5, 10, 10}, 4.0f, 3, 3);
    CHECK(c.x0 == 0 && c.y0 == 0 && c.x1 == 3 && c.y1 == 3 && c.Count() == 9);
    CHECK(c.Contains(2, 2) && !c.Contains(3, 0));
    CHECK(CellRect{2, 2, 2, 5}.Empty() && CellRect{2, 2, 2, 5}.Count() == 0);

    DirtyRegion d;
    d.Add(Box{}); // empty boxes are ignored
    CHECK(d.Empty());
    d.Add(Box::Around({0, 0}, 1));
    d.Add(Box::Around({100, 0}, 1));
    CHECK(d.Boxes().size() == 2);           // far apart: kept separate
    CHECK(!d.Contains({50, 0}));            // so the gap is not dirty
    CHECK(d.Expanded(60).Contains({50, 0})); // but it is within reach of them
    d.Add(Box{0, -1, 100, 1});              // overlaps both: all three merge
    CHECK(d.Boxes().size() == 1 && d.Contains({50, 0}));

    d.Clear();
    for (int k = 0; k <= int(tuning::kMaxDirtyBoxes); ++k)
        d.Add(Box::Around({100.0f * k, 0}, 1));
    CHECK(d.Boxes().size() == 1); // too many: collapsed into their bounding box
    CHECK(d.Contains({0, 0}) && d.Contains({100.0f * tuning::kMaxDirtyBoxes, 0}));
}

// ---------------------------------------------------------------------------
void TestScriptedEdits(Executor *exec, const char *label)
{
    std::printf("scripted edits (%s)\n", label);
    OptimizerParams params;
    Editor          editor(24.0f, 1.0f, params);
    editor.SetExecutor(exec);
    editor.Reset(1);

    float kinError = 0.0f;
    int   drag     = 0;
    for (const demo::Drag &d : demo::ScriptedDrags()) {
        for (Vec2 c : demo::StampCentres(d)) {
            demo::EditTiming t;
            EditRegion       region;
            if (editor.Stamp(c, d.r, d.add, t, region))
                kinError = std::max(kinError, demo::CheckSplitKinematics(editor.Tracker()));
        }
        uint32_t sum = demo::LabelChecksum(editor);
        std::printf("  %d. %-45s checksum %08x\n", drag + 1, d.what, sum);
        CHECK(sum == kGoldenChecksums[drag]);
        CHECK(demo::VerifyComponents(editor));
        CHECK(editor.Tracker().UnattachedHoles() == 0);
        ++drag;
    }
    CHECK(drag == int(std::size(kGoldenChecksums)));
    CHECK(editor.Mesh().watertight);
    CHECK(editor.Mesh().overflowCells == 0);
    CHECK(kinError < 1e-4f);
}

void Apply(Editor &editor, const demo::Drag &d)
{
    for (Vec2 c : demo::StampCentres(d)) {
        demo::EditTiming t;
        EditRegion       region;
        editor.Stamp(c, d.r, d.add, t, region);
    }
}

std::vector<int> ComponentIds(const Editor &editor)
{
    std::vector<int> ids;
    for (const auto &c : editor.Tracker().Components())
        ids.push_back(c.id);
    return ids;
}

// ---------------------------------------------------------------------------
// After the scripted edits, re-mesh the edited shape finer and back. The edits
// stay and the mesh stays consistent with the canvas. Going finer, every
// component keeps its ID (and pieces the coarse grid missed may appear).
// Going coarser, pieces smaller than about one generator disc can vanish, but
// the main body keeps its ID.
void TestRegrid()
{
    std::printf("regrid\n");
    Editor editor(24.0f, 1.0f, OptimizerParams{});
    editor.Reset(1);
    for (const demo::Drag &d : demo::ScriptedDrags())
        Apply(editor, d);
    const std::vector<int> before  = ComponentIds(editor);
    const size_t           surface = editor.Canvas().SurfaceCount();
    int                    body    = -1;
    float                  bodyArea = 0.0f;
    for (const auto &c : editor.Tracker().Components())
        if (c.mass.area > bodyArea)
            body = c.id, bodyArea = c.mass.area;

    unsigned seed = 2;
    for (float r : {12.0f, 24.0f}) {
        bool finer = r < editor.Radius();
        editor.Regrid(r, seed++);
        std::vector<int> after = ComponentIds(editor);
        std::printf("  r = %2.0f: %d x %d cells, %zu component(s)\n", r, editor.Sampler().GridW(),
                    editor.Sampler().GridH(), after.size());
        CHECK(editor.Radius() == r);
        CHECK(editor.Canvas().SurfaceCount() == surface); // the edits are kept
        CHECK(editor.Mesh().watertight);
        CHECK(editor.Tracker().UnattachedHoles() == 0);
        CHECK(demo::VerifyComponents(editor));
        CHECK(std::find(after.begin(), after.end(), body) != after.end());
        if (finer)
            for (int id : before)
                CHECK(std::find(after.begin(), after.end(), id) != after.end());
    }
}

// ---------------------------------------------------------------------------
// A cut narrower than the default generator spacing: a 16-voxel-wide slit top
// to bottom splits the canvas in two. Cells 24 apart straddle the slit and
// keep the halves joined; cells 8 apart resolve it. (Measured: a cut
// separates once it is about one spacing wide; right at that width the local
// optimisation may need a global re-mesh, Regrid, to finish.)
void TestThinCut()
{
    std::printf("thin cut\n");
    const demo::Drag slit{"slit", {512, 20}, {512, 1000}, 8, false};
    for (float r : {24.0f, 8.0f}) {
        Editor editor(r, 1.0f, OptimizerParams{});
        editor.Reset(1);
        Apply(editor, slit);
        size_t mesh = editor.Tracker().Components().size();
        std::printf("  r = %2.0f: %zu mesh component(s)\n", r, mesh);
        bool consistent = demo::VerifyComponents(editor);
        CHECK(editor.Mesh().watertight);
        if (r == 24.0f)
            CHECK(mesh == 1); // too coarse: the halves stay joined
        else
            CHECK(mesh == 2 && consistent);
    }
}

// ---------------------------------------------------------------------------
// Two carves on opposite lobes with no extraction in between: the dirty
// region keeps them apart, and the incremental mesh must equal a fresh
// optimiser's full extraction of the same generators.
void TestBatchedEdits()
{
    std::printf("batched edits\n");
    const float D = 1024, r = 24;
    Canvas      canvas(D, D, 1.0f);
    canvas.RasterizeShape(MakeHeart(512, 512, 0.8f * D, 4096));
    poisson::CpuSampler sampler(D, D, r, 30, 1);
    auto generators = [&] { return reinterpret_cast<const Vec2 *>(sampler.Cells().data()); };
    VoroOptimizer opt(D, D, r);
    opt.SetTargets(canvas.Points());
    opt.SetOccupancy(canvas.InsideMasks(), canvas.TilesX(), canvas.TilesY(), canvas.VoxelSize());
    opt.SetGenerators(generators(), sampler.GridW(), sampler.GridH(), sampler.CellSize());
    opt.Optimize();
    opt.Extract();

    for (Vec2 c : {Vec2{250, 250}, Vec2{780, 250}}) {
        Canvas::Edit e = canvas.StampDisc(c, 40, false);
        opt.UpdateTargets(e.dirtyPoints, canvas.Points());
        opt.UpdateOccupancy(canvas.InsideMasks(), e.tiles);
        CellRect cells = CellsCovering(Box::Around(c, 40 + reach::kResample * r), sampler.CellSize(),
                                            sampler.GridW(), sampler.GridH());
        sampler.Resample(cells);
        opt.UpdateGenerators(generators(), cells);
        opt.BeginSchedule(100, cells);
        opt.Optimize();
    }
    CHECK(opt.Dirty().Boxes().size() == 2);
    VoroMesh2D inc = opt.Extract();
    CHECK(opt.Dirty().Empty());

    VoroOptimizer ref(D, D, r);
    ref.SetTargets(canvas.Points());
    ref.SetOccupancy(canvas.InsideMasks(), canvas.TilesX(), canvas.TilesY(), canvas.VoxelSize());
    ref.SetGenerators(inc.generators.data(), sampler.GridW(), sampler.GridH(), sampler.CellSize());
    VoroMesh2D full = ref.Extract();

    std::printf("  incremental clipped %d of %d cells\n", inc.clippedCells, full.clippedCells);
    CHECK(inc.clippedCells < full.clippedCells); // only the cells near the two edits
    CHECK(inc.watertight && full.watertight && inc.loops == full.loops);
    CHECK(inc.inside == full.inside);
    CHECK(inc.cellStart == full.cellStart && inc.cellNeighbors == full.cellNeighbors);
    bool sameVerts = inc.cellVerts.size() == full.cellVerts.size();
    for (size_t k = 0; sameVerts && k < inc.cellVerts.size(); ++k)
        sameVerts = inc.cellVerts[k].x == full.cellVerts[k].x && inc.cellVerts[k].y == full.cellVerts[k].y;
    CHECK(sameVerts);
    CHECK(inc.edges == full.edges);
    CHECK(inc.pointOwner == full.pointOwner);
}

} // namespace

int main()
{
    JPH::RegisterDefaultAllocator();
    JPH::Factory::sInstance = new JPH::Factory();
    JPH::RegisterTypes();
    {
        TestRegion();
        TestScriptedEdits(nullptr, "serial");

        int threads = int(std::max(2u, std::thread::hardware_concurrency()));
        JPH::JobSystemThreadPool pool(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, threads - 1);
        JoltExecutor             exec(pool);
        std::printf("(%d threads)\n", threads);
        TestScriptedEdits(&exec, "Jolt pool");

        TestBatchedEdits();
        TestRegrid();
        TestThinCut();
    }
    JPH::UnregisterTypes();
    delete JPH::Factory::sInstance;
    JPH::Factory::sInstance = nullptr;

    if (gFailures)
        std::printf("%d check(s) FAILED\n", gFailures);
    else
        std::printf("all checks passed\n");
    return gFailures ? 1 : 0;
}
