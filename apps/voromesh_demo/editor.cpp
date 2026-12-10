#include "editor.h"

namespace demo {

static_assert(sizeof(poisson::Sample) == sizeof(Vec2), "Poisson cells are copied as generators");

Editor::Editor(float radius, float voxel, const voromesh::OptimizerParams &params)
    : mRadius(radius), mLocalIterations(params.localIterations), mCanvas(kDomain, kDomain, voxel),
      mOpt(kDomain, kDomain, radius, params)
{
}

float Editor::Reset(unsigned seed)
{
    mCanvas.RasterizeShape(voromesh::MakeHeart(0.5f * kDomain, 0.5f * kDomain, 0.8f * kDomain, 4096));
    float ms = Reseed(seed);
    mTracker.Clear();
    UpdateComponents();
    return ms;
}

float Editor::Regrid(float radius, unsigned seed)
{
    // The spacing sizes the optimiser's grids, reaches and learning rate, so
    // it gets a new optimiser (same settings, same executor).
    voromesh::Executor *exec = mOpt.GetExecutor();
    mRadius                  = radius;
    mOpt                     = voromesh::VoroOptimizer(kDomain, kDomain, radius, mOpt.Params());
    mOpt.SetExecutor(exec);
    float ms = Reseed(seed);
    mTracker.ForgetCells(); // cell indices now name the new grid's cells
    UpdateComponents();
    return ms;
}

float Editor::Reseed(unsigned seed)
{
    mOpt.SetTargets(mCanvas.Points());
    mOpt.SetOccupancy(mCanvas.InsideMasks(), mCanvas.TilesX(), mCanvas.TilesY(), mCanvas.VoxelSize());
    mSampler = std::make_unique<poisson::CpuSampler>(kDomain, kDomain, mRadius, 30, seed);
    mOpt.SetGenerators(Generators(), mSampler->GridW(), mSampler->GridH(), mSampler->CellSize());
    float ms = mOpt.Optimize();
    mMesh    = mOpt.Extract();
    return ms;
}

bool Editor::Stamp(Vec2 c, float brush, bool add, EditTiming &t, voromesh::EditRegion &region)
{
    // 1. Canvas.
    auto t0 = Clock::now();
    voromesh::Canvas::Edit e = mCanvas.StampDisc(c, brush, add);
    auto t1 = Clock::now();
    if (!e.Changed())
        return false;

    // 2. Changed points and occupancy tiles into the optimiser.
    region.disc  = voromesh::Box::Around(c, brush);
    region.tiles = e.tiles;
    mOpt.UpdateTargets(e.dirtyPoints, mCanvas.Points());
    mOpt.UpdateOccupancy(mCanvas.InsideMasks(), region.tiles);
    auto t2 = Clock::now();

    // 3. Generators within reach of the disc are re-darted ...
    voromesh::Box resample = voromesh::Box::Around(c, brush + voromesh::reach::kResample * mRadius);
    region.cells = voromesh::CellsCovering(resample, mSampler->CellSize(), mSampler->GridW(), mSampler->GridH());
    const voromesh::CellRect &cells = region.cells;
    t.poissonInnerMs = mSampler->Resample(cells);
    mOpt.UpdateGenerators(Generators(), cells);
    auto t3 = Clock::now();

    // 4. ... then optimised.
    mOpt.BeginSchedule(mLocalIterations, cells);
    t.optimizeInnerMs = mOpt.Optimize();
    auto t4 = Clock::now();

    // 5. Extract.
    mMesh   = mOpt.Extract();
    auto t5 = Clock::now();

    // 6. Components.
    t.labelUploads = UpdateComponents();
    auto t6        = Clock::now();

    t.canvasMs     = Ms(t0, t1);
    t.inputsMs     = Ms(t1, t2);
    t.poissonMs    = Ms(t2, t3);
    t.optimizeMs   = Ms(t3, t4);
    t.extractMs    = Ms(t4, t5);
    t.componentsMs = Ms(t5, t6);
    t.totalMs      = Ms(t0, t6);
    t.unionFindMs  = mTracker.UnionFindMs();
    t.ownersMs     = mMesh.ownersMs;
    t.removed      = e.removed;
    t.added        = e.added;
    t.cells        = region.cells.Count();
    t.clipped      = mMesh.clippedCells;
    t.cellsMs      = mMesh.cellsMs;
    t.assemblyMs   = mMesh.assemblyMs;
    return true;
}

std::vector<Vec2> Editor::SurfacePoints() const
{
    std::vector<Vec2> pts;
    for (Vec2 p : mCanvas.Points())
        if (p.x >= 0.0f)
            pts.push_back(p);
    return pts;
}

void Editor::SetExecutor(voromesh::Executor *exec)
{
    mOpt.SetExecutor(exec);
    mTracker.SetExecutor(exec);
}

const Vec2 *Editor::Generators() const
{
    return reinterpret_cast<const Vec2 *>(mSampler->Cells().data());
}

int Editor::UpdateComponents()
{
    mTracker.Update(mMesh, mCanvas.Points());
    const std::vector<int> &labels  = mTracker.PointLabels();
    int                     changed = 0;
    for (int id = 0; id < (int)labels.size(); ++id)
        if (mCanvas.PointLabels()[id] != labels[id]) {
            mCanvas.SetPointLabel(id, labels[id]);
            ++changed;
        }
    return changed;
}

} // namespace demo
