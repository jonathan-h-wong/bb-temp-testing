// ---------------------------------------------------------------------------
// voromesh_demo – interactive local editing of a 2D VoroMesh.
//
// The pieces live in apps/voromesh_demo/:
//   editor       canvas + Poisson sampler + optimiser + components, and the
//                local pipeline each brush stamp runs (see editor.h)
//   render       legacy-GL drawing of the editor's state
//   diagnostics  accuracy, consistency checks and timing reports
//   script       the scripted edit sequence of --shot (also run by the tests)
// This file is the application: options, the Jolt job pool the parallel
// loops run on, the window, input, and the two modes below.
//
// Controls
//   Left drag     carve (disc -> outside)
//   Right drag    add (disc -> inside)
//   Wheel / [ ]   brush radius (down to 2 voxels)
//   , / .         finer / coarser generators: the Poisson radius steps along
//                 6 8 12 16 24 32 48, and the current shape is re-meshed
//                 (edits and component IDs are kept). Finer cells resolve
//                 narrower cuts and features, at a cost of about 1 / radius^2.
//   - / =         fewer / more optimisation steps per stamp (0 shows the raw reseed)
//   R             reset to the heart (global optimisation)
//   F / V         toggle fill (interior + shell cells) / surface-band cell edges
//   G / T         toggle shell generators / canvas surface points
//   C             toggle component colouring
//   P             toggle parallel optimisation, extraction and components
//   Esc           quit (prints edit timing statistics)
//
// Usage: voromesh_demo [radius=24] [raster=1024] [localIterations=100] [--threads N] [--shot prefix]
//   radius            starting Poisson radius of the generators (domain is
//                     1024 x 1024); change it at runtime with , and .
//   raster            canvas resolution across the domain (voxel = 1024 / raster)
//   localIterations   optimisation steps after each stamp
//   --threads         threads for the parallel loops (default: all hardware
//                     threads; 1 = serial)
//   --shot            run the scripted edit sequence (script.h), print
//                     timings, component events and checks, save
//                     <prefix>_before.png, <prefix>_step<k>.png and
//                     <prefix>_after.png, then exit
// ---------------------------------------------------------------------------
#include "voromesh_demo/diagnostics.h"
#include "voromesh_demo/editor.h"
#include "voromesh_demo/render.h"
#include "voromesh_demo/script.h"

#include "voromesh/jolt_executor.h"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h> // cMaxPhysicsJobs / cMaxPhysicsBarriers
#include <Jolt/RegisterTypes.h>

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using namespace demo;

struct Options
{
    float                     radius = 24.0f;
    int                       raster = 1024;
    voromesh::OptimizerParams params;
    std::string               shot;
    int                       threads = 0; // 0 = all hardware threads
};

constexpr const char *kUsage =
    "usage: voromesh_demo [radius=24] [raster=1024] [localIterations=100] [--threads N] [--shot prefix]";

Options ParseOptions(int argc, char **argv)
{
    Options                   opt;
    std::vector<const char *> pos;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--shot") && i + 1 < argc)
            opt.shot = argv[++i];
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc)
            opt.threads = std::atoi(argv[++i]);
        else if (argv[i][0] == '-' && argv[i][1] == '-')
            throw std::runtime_error(std::string("unknown option ") + argv[i] + "\n" + kUsage);
        else
            pos.push_back(argv[i]);
    }
    if (pos.size() > 3)
        throw std::runtime_error(std::string("too many arguments\n") + kUsage);
    if (pos.size() > 0) opt.radius = (float)std::atof(pos[0]);
    if (pos.size() > 1) opt.raster = std::atoi(pos[1]);
    if (pos.size() > 2) opt.params.localIterations = std::atoi(pos[2]);
    if (!(opt.radius > 0.0f) || opt.raster <= 0 || opt.params.localIterations < 0 || opt.threads < 0)
        throw std::runtime_error(std::string("invalid argument\n") + kUsage);
    return opt;
}

// Jolt's global state. Only the job system is used so far; the factory and
// type registration are what shape creation (convex hulls) will need.
struct JoltRuntime
{
    JoltRuntime()
    {
        JPH::RegisterDefaultAllocator();
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    }
    ~JoltRuntime()
    {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
};

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

// The smallest brush, in canvas voxels: below a voxel a stamp changes nothing.
constexpr float kMinBrushVoxels = 2.0f;

// The Poisson radii , and . step through (world units; the domain is 1024).
constexpr float kRadii[] = {6, 8, 12, 16, 24, 32, 48};

// The next radius on the ladder below (step < 0) or above (step > 0) r, or r
// itself at either end. A starting radius between rungs steps to the
// neighbouring rung.
float NextRadius(float r, int step)
{
    float next = r;
    if (step < 0) {
        for (float c : kRadii)
            if (c < r)
                next = c; // the largest rung below r
    } else {
        for (auto it = std::rbegin(kRadii); it != std::rend(kRadii); ++it)
            if (*it > r)
                next = *it; // the smallest rung above r
    }
    return next;
}
struct Input
{
    bool   reset          = false;
    bool   toggleFill     = false;
    bool   toggleEdges    = false;
    bool   toggleGens     = false;
    bool   toggleTgts     = false;
    bool   toggleComps    = false;
    bool   toggleParallel = false;
    int    brushStep      = 0;
    int    radiusStep     = 0;
    int    iterStep       = 0;
    double scroll         = 0.0;
};

void KeyCallback(GLFWwindow *window, int key, int, int action, int)
{
    if (action != GLFW_PRESS && action != GLFW_REPEAT)
        return;
    auto *in = static_cast<Input *>(glfwGetWindowUserPointer(window));
    switch (key) {
    case GLFW_KEY_ESCAPE:        glfwSetWindowShouldClose(window, GLFW_TRUE); break;
    case GLFW_KEY_R:             in->reset = true; break;
    case GLFW_KEY_F:             in->toggleFill = true; break;
    case GLFW_KEY_V:             in->toggleEdges = true; break;
    case GLFW_KEY_G:             in->toggleGens = true; break;
    case GLFW_KEY_T:             in->toggleTgts = true; break;
    case GLFW_KEY_C:             in->toggleComps = true; break;
    case GLFW_KEY_P:             in->toggleParallel = true; break;
    case GLFW_KEY_RIGHT_BRACKET: in->brushStep = +1; break;
    case GLFW_KEY_LEFT_BRACKET:  in->brushStep = -1; break;
    case GLFW_KEY_COMMA:         in->radiusStep = -1; break;
    case GLFW_KEY_PERIOD:        in->radiusStep = +1; break;
    case GLFW_KEY_EQUAL:         in->iterStep = +1; break;
    case GLFW_KEY_MINUS:         in->iterStep = -1; break;
    default: break;
    }
}

void ScrollCallback(GLFWwindow *window, double, double yoff)
{
    static_cast<Input *>(glfwGetWindowUserPointer(window))->scroll += yoff;
}

// ---------------------------------------------------------------------------
// Session: the editor plus what the application keeps about it
// ---------------------------------------------------------------------------
struct Session
{
    Editor     &editor;
    Renderer    renderer;
    ViewOptions view;
    EditStats   stats;
    EditTiming  last;

    /// Runs one stamp, records its stats, and refreshes the drawing.
    bool Stamp(Vec2 c, float r, bool add)
    {
        voromesh::EditRegion region;
        if (!editor.Stamp(c, r, add, last, region))
            return false;
        stats.edits.push_back(last);
        renderer.Flash(voromesh::CellsBox(region.cells, editor.Sampler().CellSize()));
        renderer.Rebuild(editor);
        return true;
    }
};

// ---------------------------------------------------------------------------
// Scripted mode (--shot)
// ---------------------------------------------------------------------------
int RunScripted(Session &s, GLFWwindow *window, const Options &opt)
{
    const std::string &shot = opt.shot;
    int                fbW, fbH;
    glfwGetFramebufferSize(window, &fbW, &fbH);
    s.renderer.Draw(fbW, fbH, 0.0f, s.view, nullptr, 0.0f, false);
    std::string before = shot + "_before.png";
    std::printf("%s %s\n", SavePng(before, fbW, fbH) ? "Saved" : "FAILED to save", before.c_str());
    glfwSwapBuffers(window);

    // The component events are printed under the stamp that caused them.
    std::printf("Scripted edits (%d local iterations each):\n", opt.params.localIterations);
    bool  consistent = true;
    float kinError   = 0.0f;
    int   step       = 0;
    for (const Drag &d : ScriptedDrags()) {
        std::printf(" %d. %s\n", ++step, d.what);
        for (Vec2 c : StampCentres(d))
            if (s.Stamp(c, d.r, d.add)) {
                PrintEdit(d.add ? "add" : "carve", c, s.last, opt.params.localIterations);
                PrintEvents(s.editor.Tracker());
                kinError = std::max(kinError, CheckSplitKinematics(s.editor.Tracker()));
            }
        const voromesh::ComponentTracker &tr = s.editor.Tracker();
        std::printf("    -> %zu component(s), %d loop(s), holes attached %d, cells labelled by region %d, "
                    "unlabelled points %d, checksum %08x\n",
                    tr.Components().size(), s.editor.Mesh().loops, tr.AttachedHoles(), tr.InheritedCells(),
                    tr.OrphanPoints(), LabelChecksum(s.editor));
        consistent &= VerifyComponents(s.editor);
        s.renderer.Draw(fbW, fbH, 1.0f, s.view, nullptr, 0.0f, false);
        std::string png = shot + "_step" + std::to_string(step) + ".png";
        if (!SavePng(png, fbW, fbH))
            std::printf("FAILED to save %s\n", png.c_str());
        glfwSwapBuffers(window);
    }
    s.stats.Print();
    PrintMesh("after edits", s.editor);
    std::printf("Components consistent with the canvas after every drag: %s\n", consistent ? "yes" : "NO");
    std::printf("Split kinematics round trip (pieces merged back vs parent), max error: %.3g\n", kinError);

    s.renderer.Draw(fbW, fbH, 1.0f, s.view, nullptr, 0.0f, false); // dt > flash time: no highlight
    std::string after = shot + "_after.png";
    std::printf("%s %s\n", SavePng(after, fbW, fbH) ? "Saved" : "FAILED to save", after.c_str());
    glfwSwapBuffers(window);
    return s.editor.Mesh().watertight && consistent ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Interactive mode
// ---------------------------------------------------------------------------
void RunInteractive(Session &s, GLFWwindow *window, voromesh::Executor *exec, int threads)
{
    Input input;
    glfwSetWindowUserPointer(window, &input);
    glfwSetKeyCallback(window, &KeyCallback);
    glfwSetScrollCallback(window, &ScrollCallback);

    Editor  &editor   = s.editor;
    bool     parallel = exec != nullptr;
    unsigned seed     = 1;
    float    brush    = 2.0f * editor.Radius();
    auto     prevTime = Clock::now();
    float    fpsAccum = 0.0f, fps = 0.0f, titleTimer = 0.0f;
    int      fpsFrames = 0;
    bool     stroking  = false;
    Vec2     lastStamp{0, 0};

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        auto  now = Clock::now();
        float dt  = std::chrono::duration<float>(now - prevTime).count();
        prevTime  = now;

        if (input.reset) {
            editor.Reset(++seed);
            s.renderer.Rebuild(editor);
            input.reset = false;
        }
        if (input.brushStep != 0 || input.scroll != 0.0) {
            float steps = float(input.brushStep) + float(input.scroll);
            brush       = std::clamp(brush * std::pow(1.15f, steps), kMinBrushVoxels * editor.Canvas().VoxelSize(),
                                     250.0f);
            input.brushStep = 0;
            input.scroll    = 0.0;
        }
        if (input.radiusStep != 0) {
            float r = editor.Radius(), next = NextRadius(r, input.radiusStep);
            if (next != r) {
                float ms = editor.Regrid(next, ++seed);
                std::printf("Poisson radius %.0f -> %d x %d generator cells (regrid + global optimisation %.0f ms)\n",
                            next, editor.Sampler().GridW(), editor.Sampler().GridH(), ms);
                PrintEvents(editor.Tracker());
                s.renderer.Rebuild(editor);
            } else {
                std::printf("Poisson radius %.0f is the %s on the ladder\n", r,
                            input.radiusStep < 0 ? "finest" : "coarsest");
            }
            input.radiusStep = 0;
        }
        if (input.iterStep != 0) {
            // Step along a fixed ladder, starting from the nearest rung.
            static constexpr int kLadder[] = {0, 10, 25, 50, 100, 200, 400};
            constexpr int        kRungs    = int(std::size(kLadder));
            int rung = 0;
            while (rung + 1 < kRungs && kLadder[rung + 1] <= editor.LocalIterations())
                ++rung;
            rung = std::clamp(rung + input.iterStep, 0, kRungs - 1);
            editor.SetLocalIterations(kLadder[rung]);
            std::printf("Local optimisation: %d iterations per stamp\n", kLadder[rung]);
            input.iterStep = 0;
        }
        ViewOptions &v = s.view;
        if (input.toggleFill)  { v.fill = !v.fill;             input.toggleFill = false; }
        if (input.toggleEdges) { v.edges = !v.edges;           input.toggleEdges = false; }
        if (input.toggleGens)  { v.generators = !v.generators; input.toggleGens = false; }
        if (input.toggleTgts)  { v.surface = !v.surface;       input.toggleTgts = false; }
        if (input.toggleComps) { v.components = !v.components; input.toggleComps = false; }
        if (input.toggleParallel) {
            parallel = exec && !parallel;
            editor.SetExecutor(parallel ? exec : nullptr);
            std::printf("Parallel loops: %s\n", parallel ? "on" : "off");
            input.toggleParallel = false;
        }

        int winW, winH, fbW, fbH;
        glfwGetWindowSize(window, &winW, &winH);
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (winW <= 0 || winH <= 0 || fbW <= 0 || fbH <= 0) { // minimized
            glfwWaitEvents();
            continue;
        }

        // Cursor -> world, through the centred square viewport.
        double mx, my;
        glfwGetCursorPos(window, &mx, &my);
        float fbScale = float(fbW) / float(winW);
        int   side    = std::min(fbW, fbH);
        Vec2  cursor{float((mx * fbScale - (fbW - side) / 2) / side * kDomain),
                     float((my * fbScale - (fbH - side) / 2) / side * kDomain)};

        bool carve = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
        bool add   = !carve && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        if (carve || add) {
            // Stamp on press, then every quarter brush radius of travel.
            if (!stroking || std::hypot(cursor.x - lastStamp.x, cursor.y - lastStamp.y) >= 0.25f * brush) {
                if (s.Stamp(cursor, brush, add))
                    PrintEvents(editor.Tracker());
                lastStamp = cursor;
            }
            stroking = true;
        } else {
            stroking = false;
        }

        bool addHint = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        s.renderer.Draw(fbW, fbH, dt, s.view, &cursor, brush, addHint);
        glfwSwapBuffers(window);

        fpsAccum += dt;
        ++fpsFrames;
        titleTimer += dt;
        if (fpsAccum >= 0.5f) {
            fps       = fpsFrames / fpsAccum;
            fpsAccum  = 0.0f;
            fpsFrames = 0;
        }
        if (titleTimer >= 0.1f) {
            titleTimer = 0.0f;
            const voromesh::VoroMesh2D &mesh = editor.Mesh();
            const EditTiming           &last = s.last;
            char title[448];
            std::snprintf(title, sizeof(title),
                          "VoroMesh 2D [%s] | brush %.0f | r %.0f | opt %d it | last edit %.2f ms (canvas %.2f, "
                          "in %.2f, poisson %.2f, opt %.2f, extract %.2f, comps %.2f) | %zu edits | "
                          "%d shell / %d band cells | %s, %d loop(s), %zu component(s) | %.0f fps",
                          parallel ? (std::to_string(threads) + " threads").c_str() : "serial", brush, editor.Radius(),
                          editor.LocalIterations(), last.totalMs, last.canvasMs, last.inputsMs,
                          last.poissonMs, last.optimizeMs, last.extractMs, last.componentsMs, s.stats.edits.size(),
                          mesh.shellCells, mesh.bandCells, mesh.watertight ? "watertight" : "NOT WATERTIGHT",
                          mesh.loops, editor.Tracker().Components().size(), fps);
            glfwSetWindowTitle(window, title);
        }
    }
    s.stats.Print();
}

int Run(const Options &opt)
{
    float voxel = kDomain / opt.raster;

    // One pool for everything: topology runs between physics updates, so the
    // workers physics uses are idle then. Workers + the calling thread = threads.
    JoltRuntime jolt;
    int         threads = opt.threads > 0 ? opt.threads : int(std::max(1u, std::thread::hardware_concurrency()));
    std::unique_ptr<JPH::JobSystemThreadPool> pool;
    std::unique_ptr<voromesh::JoltExecutor>   exec;
    if (threads > 1) {
        pool = std::make_unique<JPH::JobSystemThreadPool>(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, threads - 1);
        exec = std::make_unique<voromesh::JoltExecutor>(*pool);
    }

    Editor editor(opt.radius, voxel, opt.params);
    editor.SetExecutor(exec.get());
    auto  r0       = Clock::now();
    float globalMs = editor.Reset(1);
    std::printf("Threads: %s\n",
                exec ? (std::to_string(threads) + " (Jolt JobSystemThreadPool)").c_str() : "1 (serial)");
    std::printf("Canvas %d x %d (voxel %.3f), Poisson r = %.1f -> %d x %d generator cells\n", opt.raster, opt.raster,
                voxel, opt.radius, editor.Sampler().GridW(), editor.Sampler().GridH());
    std::printf("Reset + global optimisation (%d it): %.3f ms optimise, %.3f ms wall\n", opt.params.iterations,
                globalMs, Ms(r0, Clock::now()));
    PrintMesh("heart", editor);

    glfwSetErrorCallback([](int code, const char *msg) { std::fprintf(stderr, "GLFW error %d: %s\n", code, msg); });
    if (!glfwInit())
        throw std::runtime_error("glfwInit failed");
    glfwWindowHint(GLFW_SAMPLES, 4);
    glfwWindowHint(GLFW_STENCIL_BITS, 8); // interior fill
    GLFWwindow *window = glfwCreateWindow(900, 900, "VoroMesh 2D", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        throw std::runtime_error("glfwCreateWindow failed");
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    Session s{editor, Renderer{}, {}, {}, {}};
    s.renderer.Rebuild(editor);
    int rc = 0;
    if (!opt.shot.empty())
        rc = RunScripted(s, window, opt);
    else
        RunInteractive(s, window, exec.get(), threads);
    glfwDestroyWindow(window);
    glfwTerminate();
    return rc;
}

} // namespace

int main(int argc, char **argv)
{
    try {
        return Run(ParseOptions(argc, argv));
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Fatal: %s\n", e.what());
        return 1;
    }
}
