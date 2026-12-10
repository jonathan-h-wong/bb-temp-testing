#include "diagnostics.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>

namespace demo {

namespace {

float SegmentDistance(Vec2 p, Vec2 a, Vec2 b)
{
    float ex = b.x - a.x, ey = b.y - a.y;
    float l2 = ex * ex + ey * ey;
    float t  = l2 > 0.0f ? std::clamp(((p.x - a.x) * ex + (p.y - a.y) * ey) / l2, 0.0f, 1.0f) : 0.0f;
    return std::hypot(p.x - a.x - t * ex, p.y - a.y - t * ey);
}

} // namespace

Accuracy MeasureAccuracy(const voromesh::VoroMesh2D &mesh, const std::vector<Vec2> &targets)
{
    Accuracy acc;
    if (mesh.edges.empty() || targets.empty())
        return acc;
    for (Vec2 p : targets) {
        float best = 1e30f;
        for (auto [a, b] : mesh.edges)
            best = std::min(best, SegmentDistance(p, mesh.vertices[a], mesh.vertices[b]));
        acc.meanToMesh += best;
        acc.maxToMesh = std::max(acc.maxToMesh, best);
    }
    acc.meanToMesh /= targets.size();
    for (Vec2 v : mesh.vertices) {
        float best = 1e30f;
        for (Vec2 p : targets)
            best = std::min(best, std::hypot(p.x - v.x, p.y - v.y));
        acc.meanToTargets += best;
        acc.maxToTargets = std::max(acc.maxToTargets, best);
    }
    acc.meanToTargets /= mesh.vertices.size();
    return acc;
}

bool VerifyComponents(const Editor &editor)
{
    const voromesh::Canvas           &canvas = editor.Canvas();
    const voromesh::VoroMesh2D       &mesh   = editor.Mesh();
    const voromesh::ComponentTracker &tr     = editor.Tracker();
    const int W = canvas.TilesX() * voromesh::tiles::kSize, H = canvas.TilesY() * voromesh::tiles::kSize;
    std::vector<int> label(size_t(W) * H, -1);
    std::vector<int> area, stack;
    for (int j0 = 0; j0 < H; ++j0)
        for (int i0 = 0; i0 < W; ++i0) {
            if (label[size_t(j0) * W + i0] >= 0 || !canvas.IsInside(i0, j0))
                continue;
            int id = (int)area.size();
            area.push_back(0);
            label[size_t(j0) * W + i0] = id;
            stack.push_back(j0 * W + i0);
            while (!stack.empty()) {
                int v = stack.back(), i = v % W, j = v / W;
                stack.pop_back();
                ++area[id];
                const int ni[4] = {i - 1, i + 1, i, i}, nj[4] = {j, j, j - 1, j + 1};
                for (int k = 0; k < 4; ++k)
                    if (canvas.IsInside(ni[k], nj[k]) && label[size_t(nj[k]) * W + ni[k]] < 0) {
                        label[size_t(nj[k]) * W + ni[k]] = id;
                        stack.push_back(nj[k] * W + ni[k]);
                    }
            }
        }

    // Each shell cell's centroid (inside the canvas shape by construction of
    // the occupancy) votes for the canvas component it lies in.
    float voxel = canvas.VoxelSize();
    std::unordered_map<int, int> canvasOf; // mesh component ID -> canvas component
    int split = 0, shared = 0, offCanvas = 0;
    for (size_t c = 0; c < mesh.generators.size(); ++c) {
        int id = tr.CellLabels()[c];
        if (id < 0)
            continue;
        double a = 0, cx = 0, cy = 0;
        for (int s = mesh.cellStart[c], e = mesh.cellStart[c + 1], k = s; k < e; ++k) {
            Vec2   p = mesh.cellVerts[k], q = mesh.cellVerts[k + 1 < e ? k + 1 : s];
            double cr = double(p.x) * q.y - double(q.x) * p.y;
            a += cr, cx += (p.x + q.x) * cr, cy += (p.y + q.y) * cr;
        }
        int i = int(cx / (3 * a) / voxel), j = int(cy / (3 * a) / voxel);
        int cc = (i >= 0 && j >= 0 && i < W && j < H) ? label[size_t(j) * W + i] : -1;
        if (cc < 0) {
            ++offCanvas;
            continue;
        }
        auto [it, inserted] = canvasOf.try_emplace(id, cc);
        split += !inserted && it->second != cc;
    }
    std::vector<int> owners(area.size(), 0);
    for (auto [id, cc] : canvasOf)
        shared += ++owners[cc] == 2;
    int   missed = 0;
    float r      = editor.Radius() / voxel;
    for (size_t cc = 0; cc < area.size(); ++cc)
        missed += owners[cc] == 0 && area[cc] >= 3.14159f * r * r; // at least a generator disc
    bool ok = split == 0 && shared == 0 && offCanvas == 0;
    std::printf("    verify: %zu mesh / %zu canvas components | %s (split %d, shared %d, off-canvas cells %d), "
                "%d canvas components >= one generator disc missed\n",
                tr.Components().size(), area.size(), ok ? "CONSISTENT" : "MISMATCH", split, shared, offCanvas,
                missed);
    return ok;
}

float CheckSplitKinematics(const voromesh::ComponentTracker &tr)
{
    const voromesh::Kinematics parent{{30.0f, -12.0f}, 0.4f};
    float                      worst = 0.0f;
    for (const voromesh::ComponentEvent &ev : tr.Events()) {
        if (ev.type != voromesh::ComponentEvent::Type::Split)
            continue;
        std::vector<int> ids = ev.others;
        ids.push_back(ev.id);
        std::vector<voromesh::MassProps>  parts;
        std::vector<voromesh::Kinematics> kin;
        for (int id : ids) {
            parts.push_back(tr.Find(id)->mass);
            kin.push_back(voromesh::InheritKinematics(parent, ev.before.com, parts.back().com));
        }
        voromesh::MassProps  whole  = voromesh::Combine(parts.data(), (int)parts.size());
        voromesh::Kinematics merged = voromesh::MergeKinematics(parts.data(), kin.data(), (int)parts.size(), whole);
        voromesh::Kinematics expect = voromesh::InheritKinematics(parent, ev.before.com, whole.com);
        worst = std::max({worst, std::fabs(merged.v.x - expect.v.x), std::fabs(merged.v.y - expect.v.y),
                          std::fabs(merged.w - expect.w)});
    }
    return worst;
}

uint32_t LabelChecksum(const Editor &editor)
{
    uint32_t h    = 2166136261u;
    auto     feed = [&](int v) { h = (h ^ uint32_t(v)) * 16777619u; };
    for (int v : editor.Tracker().CellLabels()) feed(v);
    for (int v : editor.Canvas().PointLabels()) feed(v);
    for (const auto &c : editor.Tracker().Components()) feed(c.id), feed(int(c.mass.area));
    return h;
}

void PrintMesh(const char *label, Editor &editor)
{
    const voromesh::VoroMesh2D &mesh  = editor.Mesh();
    float                       voxel = editor.Canvas().VoxelSize();
    float                       loss  = editor.Optimizer().EvaluateLoss();
    Accuracy acc  = MeasureAccuracy(mesh, editor.SurfacePoints());
    int      live = 0, inside = 0;
    for (size_t i = 0; i < mesh.generators.size(); ++i) {
        live += mesh.generators[i].x >= 0.0f;
        inside += mesh.inside[i];
    }
    std::printf("[%s]\n", label);
    std::printf("  canvas                   %zu surface points in %zu tiles\n", editor.Canvas().SurfaceCount(),
                editor.Canvas().SurfaceTileCount());
    std::printf("  VoroLoss (all targets)   %.4f  (RMS %.3f voxels)\n", loss, std::sqrt(loss) / voxel);
    std::printf("  cells                    %d live of %zu (%d inside), unsafe %d, overflow %d\n", live,
                mesh.generators.size(), inside, mesh.unsafeCells, mesh.overflowCells);
    std::printf("  surface band             %d cells with polygons, %d shell cells, %d promoted last pass\n",
                mesh.bandCells, mesh.shellCells, mesh.promotedCells);
    std::printf("  boundary                 %zu vertices, %zu edges, %d loop(s), %s\n", mesh.vertices.size(),
                mesh.edges.size(), mesh.loops, mesh.watertight ? "WATERTIGHT" : "NOT WATERTIGHT");
    std::printf("  surface -> mesh          mean %.3f  max %.3f voxels\n", acc.meanToMesh / voxel,
                acc.maxToMesh / voxel);
    std::printf("  mesh vertex -> surface   mean %.3f  max %.3f voxels\n", acc.meanToTargets / voxel,
                acc.maxToTargets / voxel);
    const voromesh::ComponentTracker &tr = editor.Tracker();
    std::printf("  components               %zu (holes attached %d, unattached %d), %d unlabelled surface points\n",
                tr.Components().size(), tr.AttachedHoles(), tr.UnattachedHoles(), tr.OrphanPoints());
    for (const auto &c : tr.Components())
        std::printf("    #%-3d area %9.1f  com (%6.1f, %6.1f)  inertia %.4g  loops %d\n", c.id, c.mass.area,
                    c.mass.com.x, c.mass.com.y, c.mass.inertia, c.loops);
}

void PrintEvents(const voromesh::ComponentTracker &tr)
{
    using Type   = voromesh::ComponentEvent::Type;
    int changed  = 0;
    auto list    = [](const std::vector<int> &ids) {
        std::string s;
        for (int id : ids)
            s += (s.empty() ? "#" : ", #") + std::to_string(id);
        return s;
    };
    for (const voromesh::ComponentEvent &ev : tr.Events()) {
        switch (ev.type) {
        case Type::Changed: ++changed; break;
        case Type::Created: std::printf("      created   #%d\n", ev.id); break;
        case Type::Destroyed:
            std::printf("      destroyed #%d (area %.1f)\n", ev.id, ev.before.area);
            break;
        case Type::Split:
            std::printf("      split     #%d (area %.1f) -> keeps #%d, new %s\n", ev.id, ev.before.area, ev.id,
                        list(ev.others).c_str());
            break;
        case Type::Merged:
            std::printf("      merged    %s into #%d\n", list(ev.others).c_str(), ev.id);
            break;
        }
    }
    if (changed > 0 && changed != (int)tr.Events().size())
        std::printf("      (+%d changed)\n", changed);
}

void PrintEdit(const char *what, Vec2 c, const EditTiming &t, int iterations)
{
    std::printf("  %-5s (%4.0f,%4.0f): -%3d +%3d pts, %3d cells | canvas %.3f  in %.3f  poisson %.3f  "
                "opt %.3f (%d it)  extract %.3f (%4d cells %.3f + owners %.3f + assembly %.3f)  "
                "comps %.3f (uf %.3f, %d labels) | total %.3f ms\n",
                what, c.x, c.y, t.removed, t.added, t.cells, t.canvasMs, t.inputsMs, t.poissonMs, t.optimizeMs,
                iterations, t.extractMs, t.clipped, t.cellsMs, t.ownersMs, t.assemblyMs, t.componentsMs,
                t.unionFindMs, t.labelUploads, t.totalMs);
}

void EditStats::Print() const
{
    if (edits.empty())
        return;
    auto stat = [&](const char *name, double EditTiming::*field) {
        std::vector<double> v;
        for (const EditTiming &e : edits)
            v.push_back(e.*field);
        std::sort(v.begin(), v.end());
        double mean = 0;
        for (double x : v)
            mean += x;
        mean /= v.size();
        std::printf("  %-22s mean %7.3f  median %7.3f  p95 %7.3f  max %7.3f ms\n", name, mean, v[v.size() / 2],
                    v[std::min(v.size() - 1, size_t(v.size() * 0.95))], v.back());
    };
    std::printf("Edit timings over %zu stamps (wall clock, incl. sync):\n", edits.size());
    stat("canvas stamp (CPU)", &EditTiming::canvasMs);
    stat("targets+occupancy in", &EditTiming::inputsMs);
    stat("poisson resample", &EditTiming::poissonMs);
    stat("local optimisation", &EditTiming::optimizeMs);
    stat("extract", &EditTiming::extractMs);
    stat("components", &EditTiming::componentsMs);
    stat("TOTAL", &EditTiming::totalMs);
}

} // namespace demo
