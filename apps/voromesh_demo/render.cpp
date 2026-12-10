#include "render.h"

#include <GLFW/glfw3.h> // also pulls in the system GL 1.1 header

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace demo {

namespace {

constexpr float kFlashSeconds = 0.5f; // how long a re-optimised region stays highlighted

// A distinct, stable colour per component ID (golden-ratio hue steps).
std::array<float, 3> ComponentColor(int id)
{
    float h = std::fmod(0.08f + 0.618034f * float(id), 1.0f) * 6.0f, s = 0.6f, v = 0.95f;
    float c = v * s, x = c * (1.0f - std::fabs(std::fmod(h, 2.0f) - 1.0f)), m = v - c;
    float r = 0, g = 0, b = 0;
    switch (int(h)) {
    case 0: r = c, g = x; break;
    case 1: r = x, g = c; break;
    case 2: g = c, b = x; break;
    case 3: g = x, b = c; break;
    case 4: r = x, b = c; break;
    default: r = c, b = x; break;
    }
    return {r + m, g + m, b + m};
}

void DrawArray(const std::vector<float> &xy, GLenum mode)
{
    if (xy.empty())
        return;
    glVertexPointer(2, GL_FLOAT, 0, xy.data());
    glDrawArrays(mode, 0, GLsizei(xy.size() / 2));
}

void DrawCircle(Vec2 c, float r)
{
    std::vector<float> xy;
    for (int k = 0; k < 64; ++k) {
        float a = 2.0f * 3.14159265f * k / 64;
        xy.insert(xy.end(), {c.x + r * std::cos(a), c.y + r * std::sin(a)});
    }
    DrawArray(xy, GL_LINE_LOOP);
}

} // namespace

void Renderer::Rebuild(const Editor &editor)
{
    const voromesh::VoroMesh2D       &mesh    = editor.Mesh();
    const voromesh::ComponentTracker &tracker = editor.Tracker();
    const voromesh::Canvas           &canvas  = editor.Canvas();

    mRadius = editor.Radius();
    mBatches.clear();
    mCellLines.clear();
    mBoundaryLines.clear();
    mUnlabelled.clear();
    std::unordered_map<int, size_t> batchOf;
    for (const auto &c : tracker.Components()) {
        batchOf[c.id] = mBatches.size();
        mBatches.push_back({c.id, ComponentColor(c.id), c.mass.com, {}, {}, {}, {}});
    }
    auto batch = [&](int id) -> Batch & { return mBatches[batchOf.at(id)]; };

    for (size_t i = 0; i + 1 < mesh.cellStart.size(); ++i) {
        int         s = mesh.cellStart[i], n = mesh.cellStart[i + 1] - s;
        const Vec2 *v = mesh.cellVerts.data() + s;
        if (mesh.shell[i]) {
            Batch &b = batch(tracker.CellLabels()[i]);
            for (int k = 1; k + 1 < n; ++k)
                b.shellTris.insert(b.shellTris.end(), {v[0].x, v[0].y, v[k].x, v[k].y, v[k + 1].x, v[k + 1].y});
            b.generators.insert(b.generators.end(), {mesh.generators[i].x, mesh.generators[i].y});
        }
        for (int k = 0; k < n; ++k)
            mCellLines.insert(mCellLines.end(), {v[k].x, v[k].y, v[(k + 1) % n].x, v[(k + 1) % n].y});
    }
    // Each interior is drawn with an even-odd stencil: one triangle from the
    // origin to every boundary edge of the component covers each of its
    // interior points an odd number of times, holes included.
    for (size_t e = 0; e < mesh.edges.size(); ++e) {
        Vec2   p = mesh.vertices[mesh.edges[e][0]], q = mesh.vertices[mesh.edges[e][1]];
        Batch &b = batch(tracker.CellLabels()[mesh.edgeCell[e]]);
        mBoundaryLines.insert(mBoundaryLines.end(), {p.x, p.y, q.x, q.y});
        b.interiorFan.insert(b.interiorFan.end(), {0.0f, 0.0f, p.x, p.y, q.x, q.y});
    }
    // Surface points by the label stored in the canvas.
    const std::vector<Vec2> &pts = canvas.Points();
    for (size_t id = 0; id < pts.size(); ++id) {
        if (!(pts[id].x >= 0.0f))
            continue;
        int                 label = canvas.PointLabels()[id];
        std::vector<float> &dst   = label >= 0 ? batch(label).surface : mUnlabelled;
        dst.insert(dst.end(), {pts[id].x, pts[id].y});
    }
}

void Renderer::Flash(const voromesh::Box &box)
{
    mFlashes.push_back({box, 0.0f});
}

void Renderer::Draw(int fbW, int fbH, float dt, const ViewOptions &view, const Vec2 *cursor, float brush,
                    bool addHint)
{
    glViewport(0, 0, fbW, fbH);
    glClearColor(0.07f, 0.07f, 0.09f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    int side = std::min(fbW, fbH);
    glViewport((fbW - side) / 2, (fbH - side) / 2, side, side);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0.0, kDomain, kDomain, 0.0, -1.0, 1.0); // y down
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnableClientState(GL_VERTEX_ARRAY);

    // Colour of a component's parts: its own, or the single-object palette.
    auto tint = [&](const Batch &b, float scale, float alpha, std::array<float, 3> plain) {
        if (view.components)
            glColor4f(scale * b.rgb[0], scale * b.rgb[1], scale * b.rgb[2], alpha);
        else
            glColor4f(plain[0], plain[1], plain[2], alpha);
    };

    if (view.fill) {
        glEnable(GL_STENCIL_TEST);
        const float domain[] = {0, 0, kDomain, 0, kDomain, kDomain, 0, kDomain};
        for (const Batch &b : mBatches) {
            glClear(GL_STENCIL_BUFFER_BIT);
            glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
            glStencilFunc(GL_ALWAYS, 0, 1);
            glStencilOp(GL_KEEP, GL_KEEP, GL_INVERT);
            DrawArray(b.interiorFan, GL_TRIANGLES);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glStencilFunc(GL_EQUAL, 1, 1);
            glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
            tint(b, 0.32f, 1.0f, {0.30f, 0.10f, 0.15f});
            glVertexPointer(2, GL_FLOAT, 0, domain);
            glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
        }
        glDisable(GL_STENCIL_TEST);

        for (const Batch &b : mBatches) {
            tint(b, 0.62f, 1.0f, {0.62f, 0.18f, 0.27f});
            DrawArray(b.shellTris, GL_TRIANGLES);
        }
    }

    // Recently re-optimised regions fade out.
    for (FlashRect &f : mFlashes) {
        f.age += dt;
        float a = 0.25f * (1.0f - f.age / kFlashSeconds);
        glColor4f(0.2f, 0.75f, 1.0f, std::max(a, 0.0f));
        const float rect[] = {f.box.x0, f.box.y0, f.box.x1, f.box.y0, f.box.x1, f.box.y1, f.box.x0, f.box.y1};
        glVertexPointer(2, GL_FLOAT, 0, rect);
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    }
    mFlashes.erase(std::remove_if(mFlashes.begin(), mFlashes.end(),
                                  [](const FlashRect &f) { return f.age >= kFlashSeconds; }),
                   mFlashes.end());

    if (view.edges) {
        glLineWidth(1.0f);
        glColor4f(1.0f, 1.0f, 1.0f, 0.13f);
        DrawArray(mCellLines, GL_LINES);
    }
    float pxPerUnit = side / kDomain;
    glEnable(GL_POINT_SMOOTH);
    if (view.surface) {
        glPointSize(std::clamp(1.5f * pxPerUnit, 1.5f, 3.0f));
        for (const Batch &b : mBatches) {
            tint(b, 1.0f, 0.9f, {0.35f, 0.85f, 1.0f});
            DrawArray(b.surface, GL_POINTS);
        }
        if (view.components)
            glColor4f(0.55f, 0.55f, 0.55f, 0.9f); // unlabelled
        else
            glColor4f(0.35f, 0.85f, 1.0f, 0.9f);
        DrawArray(mUnlabelled, GL_POINTS);
    }
    glLineWidth(2.5f);
    glColor4f(1.0f, 0.85f, 0.4f, 1.0f);
    DrawArray(mBoundaryLines, GL_LINES);
    if (view.generators) {
        glPointSize(std::clamp(mRadius * pxPerUnit * 0.18f, 2.0f, 6.0f));
        for (const Batch &b : mBatches) {
            if (view.components)
                glColor4f(0.5f + 0.5f * b.rgb[0], 0.5f + 0.5f * b.rgb[1], 0.5f + 0.5f * b.rgb[2], 0.9f);
            else
                glColor4f(1.0f, 1.0f, 1.0f, 0.85f);
            DrawArray(b.generators, GL_POINTS);
        }
    }
    glDisable(GL_POINT_SMOOTH);
    if (view.components) { // centre-of-mass markers
        glLineWidth(2.0f);
        for (const Batch &b : mBatches) {
            const float s = 10.0f, x[] = {b.com.x - s, b.com.y, b.com.x + s, b.com.y,
                                          b.com.x, b.com.y - s, b.com.x, b.com.y + s};
            glColor4f(1.0f, 1.0f, 1.0f, 0.95f);
            glVertexPointer(2, GL_FLOAT, 0, x);
            glDrawArrays(GL_LINES, 0, 4);
        }
    }

    if (cursor) {
        glLineWidth(1.5f);
        if (addHint)
            glColor4f(0.5f, 1.0f, 0.5f, 0.9f);
        else
            glColor4f(1.0f, 1.0f, 1.0f, 0.9f);
        DrawCircle(*cursor, brush);
    }
    glDisableClientState(GL_VERTEX_ARRAY);
}

bool SavePng(const std::string &path, int w, int h)
{
    std::vector<unsigned char> px(size_t(w) * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    stbi_flip_vertically_on_write(1);
    return stbi_write_png(path.c_str(), w, h, 3, px.data(), w * 3) != 0;
}

} // namespace demo
