// VoroOptimizer extraction: clips the Voronoi cells of the surface band,
// assigns surface points to the cells that own them, and assembles the
// watertight boundary mesh. See voro_optimizer.h.

#include "voromesh/voro_optimizer.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace voromesh {

using tuning::kCellK;
using tuning::kCellsPerExtractTask;
using tuning::kGridCellScale;
using tuning::kLossK;
using tuning::kMaxCellVerts;

namespace {

// Edge labels: >= 0 is the neighbouring cell index, -1..-4 the domain box
// sides. Boundary vertex keys shift them up by kBoxLabels to stay unsigned.
constexpr int kBoxLabels = 4;

struct DVec2
{
    double x, y;
};

struct Poly
{
    DVec2 v[kMaxCellVerts];
    int   e[kMaxCellVerts];
    int   n;
};

// Keeps the half-plane closer to the cell's generator (at the origin) than to
// the neighbour at r: <x, r> <= |r|^2 / 2. Returns false on vertex overflow.
bool ClipByBisector(Poly &poly, DVec2 r, int label)
{
    double c = 0.5 * (r.x * r.x + r.y * r.y);
    bool anyOut = false;
    for (int k = 0; k < poly.n; ++k)
        anyOut |= poly.v[k].x * r.x + poly.v[k].y * r.y - c > 0.0;
    if (!anyOut)
        return true;

    Poly out;
    out.n   = 0;
    bool ok = true;
    auto push = [&](DVec2 v, int e) {
        if (out.n < kMaxCellVerts) {
            out.v[out.n] = v;
            out.e[out.n] = e;
            ++out.n;
        } else {
            ok = false;
        }
    };
    for (int k = 0; k < poly.n; ++k) {
        DVec2  a = poly.v[k], b = poly.v[(k + 1) % poly.n];
        double fa = a.x * r.x + a.y * r.y - c;
        double fb = b.x * r.x + b.y * r.y - c;
        bool   inA = fa <= 0.0, inB = fb <= 0.0;
        if (inA)
            push(a, poly.e[k]);
        if (inA != inB) {
            double t = fa / (fa - fb);
            // Leaving the half-plane starts the new bisector edge; re-entering
            // resumes the old edge.
            push({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)}, inA ? label : poly.e[k]);
        }
    }
    poly = out;
    return ok;
}

double MaxRadius2(const Poly &poly)
{
    double r2 = 0.0;
    for (int k = 0; k < poly.n; ++k)
        r2 = std::max(r2, poly.v[k].x * poly.v[k].x + poly.v[k].y * poly.v[k].y);
    return r2;
}

} // namespace

void VoroOptimizer::BinLiveGenerators()
{
    mLiveCells.clear();
    for (int i = 0; i < NumCells(); ++i)
        if (mGenerators[i].x >= 0.0f)
            mLiveCells.push_back(i);
    mAllGrid.Build(mLiveCells, mGenerators, kGridCellScale * mSpacing);
}

// Clip the domain box by the bisectors of the nearest neighbours (in double
// precision, relative to the generator), certified by the security radius
// |cj - ci| > 2 max|v - ci|, with a brute-force fallback; then occupancy from
// the canvas at the centroid.
void VoroOptimizer::ClipCell(int i, int &unsafe, int &overflow)
{
    Cell &cell = mCells[i];
    Vec2  ci   = mGenerators[i];
    if (ci.x < 0.0f) {
        cell.n      = 0;
        cell.inside = 0;
        cell.band   = 0;
        return;
    }

    Knn<kCellK> knn;
    mAllGrid.Search(ci, knn);

    Poly   poly;
    double x0 = -double(ci.x), y0 = -double(ci.y), x1 = mWidth - double(ci.x), y1 = mHeight - double(ci.y);
    poly.v[0] = {x0, y0}, poly.e[0] = -1;
    poly.v[1] = {x1, y0}, poly.e[1] = -2;
    poly.v[2] = {x1, y1}, poly.e[2] = -3;
    poly.v[3] = {x0, y1}, poly.e[3] = -4;
    poly.n    = 4;

    bool   ok = true, certified = false;
    double r2max = MaxRadius2(poly);
    for (int k = 0; k < kCellK; ++k) {
        int j = knn.idx[k];
        if (j < 0) {
            certified = true; // every generator has been seen
            break;
        }
        if (j == i)
            continue;
        if (double(knn.d2[k]) > 4.0 * r2max) {
            certified = true;
            break;
        }
        ok &= ClipByBisector(poly, {double(mGenerators[j].x) - ci.x, double(mGenerators[j].y) - ci.y}, j);
        r2max = MaxRadius2(poly);
    }
    if (!certified && double(knn.d2[kCellK - 1]) > 4.0 * r2max)
        certified = true;

    if (!certified) {
        ++unsafe;
        for (int j : mLiveCells) {
            if (j == i || std::find(knn.idx, knn.idx + kCellK, j) != knn.idx + kCellK)
                continue;
            DVec2 r{double(mGenerators[j].x) - ci.x, double(mGenerators[j].y) - ci.y};
            if (r.x * r.x + r.y * r.y > 4.0 * r2max)
                continue;
            ok &= ClipByBisector(poly, r, j);
            r2max = MaxRadius2(poly);
        }
    }
    if (!ok)
        ++overflow;

    double area = 0.0, cx = 0.0, cy = 0.0;
    for (int k = 0; k < poly.n; ++k) {
        DVec2  a = poly.v[k], b = poly.v[(k + 1) % poly.n];
        double cr = a.x * b.y - b.x * a.y;
        area += cr;
        cx += (a.x + b.x) * cr;
        cy += (a.y + b.y) * cr;
    }
    Vec2 centroid = ci;
    if (std::fabs(area) > 1e-12) {
        centroid.x += float(cx / (3.0 * area));
        centroid.y += float(cy / (3.0 * area));
    }

    cell.inside = Occupied(centroid) ? 1 : 0;
    cell.band   = 1;
    cell.n      = poly.n;
    for (int k = 0; k < poly.n; ++k) {
        cell.v[k] = Vec2{float(ci.x + poly.v[k].x), float(ci.y + poly.v[k].y)};
        cell.e[k] = poly.e[k];
    }
}

// The inside cell that owns surface point p: its nearest generator if that
// cell is inside, else the inside neighbour whose bisector with it is closest
// to p (the boundary edge p was fitted to, as in VoroLoss).
int VoroOptimizer::OwnerOf(Vec2 p) const
{
    Knn<kLossK> knn;
    mAllGrid.Search(p, knn);
    int i0 = knn.idx[0];
    if (i0 < 0 || mCells[i0].inside)
        return i0;
    Vec2  c0 = mGenerators[i0];
    Vec2  u{p.x - c0.x, p.y - c0.y};
    float best  = FLT_MAX;
    int   owner = -1;
    for (int k = 1; k < kLossK && knn.idx[k] >= 0; ++k) {
        int j = knn.idx[k];
        if (!mCells[j].inside)
            continue;
        Vec2  e{mGenerators[j].x - c0.x, mGenerators[j].y - c0.y};
        float l = std::sqrt(Dot(e, e));
        if (l < 1e-12f)
            continue;
        float d = std::fabs(Dot(u, e) / l - 0.5f * l);
        if (d < best) {
            best  = d;
            owner = j;
        }
    }
    return owner;
}

// CSR cells and the boundary mesh from the persistent cell polygons.
// `mesh.inside` must already be set.
void VoroOptimizer::Assemble(VoroMesh2D &mesh) const
{
    const int n = NumCells();

    mesh.cellStart.assign(n + 1, 0);
    mesh.bandCells = 0;
    for (int i = 0; i < n; ++i) {
        mesh.cellStart[i + 1] = mesh.cellStart[i] + mCells[i].n;
        mesh.bandCells += mCells[i].n > 0;
    }
    mesh.cellVerts.resize(mesh.cellStart[n]);
    mesh.cellNeighbors.resize(mesh.cellStart[n]);
    for (int i = 0; i < n; ++i) {
        std::copy_n(mCells[i].v, mCells[i].n, mesh.cellVerts.begin() + mesh.cellStart[i]);
        std::copy_n(mCells[i].e, mCells[i].n, mesh.cellNeighbors.begin() + mesh.cellStart[i]);
    }

    // Boundary edges: every edge of an inside cell whose other side is an
    // outside cell or the domain box. A cell vertex sits between edges with
    // labels a and b, so it is equidistant to generators {i, a, b}; that
    // triple is its key, shared exactly by every cell that has the vertex.
    auto key = [](int a, int b, int c) {
        uint64_t v0 = uint64_t(a + kBoxLabels), v1 = uint64_t(b + kBoxLabels), v2 = uint64_t(c + kBoxLabels);
        if (v0 > v1) std::swap(v0, v1);
        if (v1 > v2) std::swap(v1, v2);
        if (v0 > v1) std::swap(v0, v1);
        return (v0 << 42) | (v1 << 21) | v2;
    };
    std::unordered_map<uint64_t, int> vertexOf;
    auto vertex = [&](uint64_t k, Vec2 p) {
        auto [it, inserted] = vertexOf.try_emplace(k, (int)mesh.vertices.size());
        if (inserted) mesh.vertices.push_back(p);
        return it->second;
    };
    mesh.shell.assign(n, 0);
    mesh.shellCells = 0;
    for (int i = 0; i < n; ++i) {
        if (!mesh.inside[i]) continue;
        const Cell &cell = mCells[i];
        const int   c    = cell.n;
        for (int k = 0; k < c; ++k) {
            int l = cell.e[k];
            if (l >= 0 && mesh.inside[l]) continue;
            int prev = cell.e[(k + c - 1) % c], next = cell.e[(k + 1) % c];
            int a = vertex(key(i, prev, l), cell.v[k]);
            int b = vertex(key(i, l, next), cell.v[(k + 1) % c]);
            mesh.edges.push_back({a, b});
            mesh.edgeCell.push_back(i);
            if (!mesh.shell[i]) {
                mesh.shell[i] = 1;
                ++mesh.shellCells;
            }
        }
    }

    // Watertight iff each vertex has exactly one outgoing and one incoming edge.
    std::vector<int> next(mesh.vertices.size(), -1), out(mesh.vertices.size(), -1), inDeg(mesh.vertices.size(), 0);
    mesh.watertight = true;
    for (size_t e = 0; e < mesh.edges.size(); ++e) {
        auto [a, b] = mesh.edges[e];
        if (next[a] != -1) mesh.watertight = false;
        next[a] = b;
        out[a]  = (int)e;
        ++inDeg[b];
    }
    for (size_t v = 0; v < next.size(); ++v)
        if (next[v] == -1 || inDeg[v] != 1) mesh.watertight = false;
    mesh.edgeLoop.assign(mesh.edges.size(), -1);
    if (mesh.watertight) {
        std::vector<uint8_t> seen(next.size(), 0);
        for (size_t v = 0; v < next.size(); ++v) {
            if (seen[v]) continue;
            for (int w = (int)v; !seen[w]; w = next[w]) {
                seen[w]               = 1;
                mesh.edgeLoop[out[w]] = mesh.loops;
            }
            ++mesh.loops;
        }
    }
}

VoroMesh2D VoroOptimizer::Extract()
{
    VoroMesh2D mesh;
    int        n = NumCells();
    if (n == 0)
        return mesh;
    auto t0 = std::chrono::steady_clock::now();

    BinLiveGenerators();

    // Cells and point owners within reach of anything that changed. A cell is
    // re-processed if its Poisson cell or its (possibly drifted) generator
    // lies in reach.
    const DirtyRegion reached  = mDirty.Expanded(reach::kExtract * mSpacing);
    const bool        allCells = !mCellsValid;
    std::vector<int>  todo;
    if (allCells) {
        mCells.assign(n, Cell{});
        todo.resize(n);
        for (int i = 0; i < n; ++i)
            todo[i] = i;
    } else if (!reached.Empty()) {
        for (int i = 0; i < n; ++i) {
            Vec2 home{(i % mGridW + 0.5f) * mGridCellSize, (i / mGridW + 0.5f) * mGridCellSize};
            if (reached.Contains(home) || (mGenerators[i].x >= 0.0f && reached.Contains(mGenerators[i])))
                todo.push_back(i);
        }
    }

    // Band cells are clipped; deep cells only take their canvas label. Each
    // chunk writes only its own cells and counters; results merge in order.
    struct ChunkOut
    {
        int              unsafe = 0, overflow = 0, clipped = 0;
        std::vector<int> band;
    };
    int                   chunks = int((todo.size() + kCellsPerExtractTask - 1) / kCellsPerExtractTask);
    std::vector<ChunkOut> outs(chunks);
    RunTasks(mExec, chunks, [&](int c) {
        ChunkOut    &out = outs[c];
        const size_t end = std::min(todo.size(), size_t(c + 1) * kCellsPerExtractTask);
        for (size_t k = size_t(c) * kCellsPerExtractTask; k < end; ++k) {
            int   i    = todo[k];
            Cell &cell = mCells[i];
            int   cls  = mGenerators[i].x < 0.0f ? 0 : Classify(mGenerators[i]);
            if (cls < 0) {
                ClipCell(i, out.unsafe, out.overflow);
                ++out.clipped;
                out.band.push_back(i);
            } else {
                cell.n      = 0;
                cell.band   = 0;
                cell.inside = uint8_t(cls);
            }
        }
    });
    int              unsafe = 0, overflow = 0, clipped = 0, promoted = 0;
    std::vector<int> band; // cells clipped in this pass
    for (const ChunkOut &out : outs) {
        unsafe += out.unsafe;
        overflow += out.overflow;
        clipped += out.clipped;
        band.insert(band.end(), out.band.begin(), out.band.end());
    }

    // A deep neighbour with the opposite label touches the surface after all
    // (its cell is wider than the band test assumed): clip it too, and check
    // its neighbours in turn.
    for (size_t w = 0; w < band.size(); ++w) {
        int i = band[w];
        for (int k = 0; k < mCells[i].n; ++k) {
            int j = mCells[i].e[k];
            if (j < 0 || mCells[j].band || mCells[j].inside == mCells[i].inside)
                continue;
            ClipCell(j, unsafe, overflow);
            ++clipped;
            ++promoted;
            band.push_back(j);
        }
    }

    mesh.unsafeCells   = unsafe;
    mesh.overflowCells = overflow;
    mesh.clippedCells  = clipped;
    mesh.promotedCells = promoted;
    auto t1            = std::chrono::steady_clock::now();

    // Owners of the surface points near the changes (all of them after a
    // reset). UpdateTargets() marked every new or moved point dirty.
    const bool allPoints = allCells || !mOwnersValid;
    mPointOwner.resize(mTargets.size(), -1);
    std::vector<int> ownerTodo;
    for (int t = 0; t < (int)mTargets.size(); ++t) {
        Vec2 p = mTargets[t];
        if (!(p.x >= 0.0f))
            mPointOwner[t] = -1;
        else if (allPoints || reached.Contains(p))
            ownerTodo.push_back(t);
    }
    RunTasks(mExec, int((ownerTodo.size() + kCellsPerExtractTask - 1) / kCellsPerExtractTask), [&](int c) {
        const size_t end = std::min(ownerTodo.size(), size_t(c + 1) * kCellsPerExtractTask);
        for (size_t k = size_t(c) * kCellsPerExtractTask; k < end; ++k)
            mPointOwner[ownerTodo[k]] = OwnerOf(mTargets[ownerTodo[k]]);
    });
    mCellsValid  = true;
    mOwnersValid = true;
    mDirty.Clear();
    auto t2      = std::chrono::steady_clock::now();

    mesh.generators = mGenerators;
    mesh.inside.resize(n);
    for (int i = 0; i < n; ++i)
        mesh.inside[i] = mCells[i].inside;
    mesh.pointOwner = mPointOwner;
    Assemble(mesh);

    auto t3         = std::chrono::steady_clock::now();
    mesh.cellsMs    = std::chrono::duration<float, std::milli>(t1 - t0).count();
    mesh.ownersMs   = std::chrono::duration<float, std::milli>(t2 - t1).count();
    mesh.assemblyMs = std::chrono::duration<float, std::milli>(t3 - t2).count();
    return mesh;
}

} // namespace voromesh
