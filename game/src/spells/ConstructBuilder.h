#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <future>
#include <vector>
#include <glm/glm.hpp>

#define TRACY_CPU_ZONE(nameStr) ZoneScopedN(nameStr)

namespace gl3 {

    struct ConstructPaint {
        std::uint8_t type = 1;
        glm::vec3 color = glm::vec3(1.0f);
        std::uint32_t material = 0;
        bool fluid = false;
    };

    // The order voxels appear in. To add one, add a case in ConstructBuilder::revealKey.
    enum class RevealOrder { CenterOut, BottomUp, AlongAxis };

    class ConstructBuilder {
    public:
        static constexpr float kMinGrowSeconds = 0.35f;   // growth stays visible
        static constexpr float kMaxBuildSeconds = 4.0f;   // finishes even if progress stalls

        // instant: ignore growth timing and write as fast as the budget allows.
        // id 0 means nobody will report progress.
        void submit(std::uint64_t id, const FormationParams& shape, const ConstructPaint& paint,
                    bool instant, RevealOrder order, std::function<void()> onDone = {}) {
            TRACY_CPU_ZONE("ConstructBuilder::Submit");
            Job job;
            job.id = id;
            job.paint = paint;
            job.instant = instant;
            job.onDone = std::move(onDone);
            job.pending = std::async(std::launch::async, &ConstructBuilder::plan, shape, paint.fluid, order);
            jobs_.push_back(std::move(job));
        }

        // Fraction (0..1) of the source material that has arrived
        void setProgress(std::uint64_t id, float progress) {
            for (Job& job : jobs_) if (job.id == id) job.progress = progress;
        }

        void clear() { jobs_.clear(); }
        bool idle() const { return jobs_.empty(); }

        template <typename ChunkManager, typename MarkChunk>
        void tick(ChunkManager* chunks, const MarkChunk& markChunk, float dt, float budgetMs) {
            TRACY_CPU_ZONE("ConstructBuilder::Tick");

            if (!chunks || jobs_.empty()) return;
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            const auto spent = [&] {
                return std::chrono::duration<float, std::milli>(Clock::now() - start).count();
            };

            std::vector<ChunkCoord> touched;
            std::vector<std::function<void()>> finished;

            for (Job& job : jobs_) {
                job.age += dt;
                if (job.pending.valid()) {
                    if (job.pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready) continue;
                    job.cells = job.pending.get();
                }

                float reveal = 1.0f;
                if (!job.instant) {
                    reveal = std::max(job.progress, job.age / kMaxBuildSeconds);
                    reveal = std::min({reveal, job.age / kMinGrowSeconds, 1.0f});
                }

                if (!job.cells.empty()) {
                    const float first = job.cells.front().key;
                    const float limit = first + reveal * (job.cells.back().key - first);
                    // every ready job gets at least one batch per frame
                    std::size_t batch = 0;
                    while (job.next < job.cells.size() && job.cells[job.next].key <= limit) {
                        write(chunks, job.cells[job.next++], job.paint, touched);
                        if (++batch % 256 == 0 && spent() > budgetMs) break;
                    }
                }

                if (job.next >= job.cells.size()) {
                    job.done = true;
                    if (job.onDone) finished.push_back(std::move(job.onDone));
                }
            }

            jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(),
                                       [](const Job& j) { return j.done; }), jobs_.end());
            for (const ChunkCoord& c : touched) markChunk(c);
            for (const auto& done : finished) done();
        }

    private:
        struct Cell { int x, y, z; float value, key; };
        struct Job {
            std::uint64_t id = 0;
            ConstructPaint paint;
            std::future<std::vector<Cell>> pending;
            std::vector<Cell> cells;
            std::size_t next = 0;
            float progress = 0.0f, age = 0.0f;
            bool instant = false, done = false;
            std::function<void()> onDone;
        };
        std::vector<Job> jobs_;

        static float revealKey(RevealOrder order, const FormationParams& shape, const glm::vec3& p) {
            switch (order) {
                case RevealOrder::BottomUp: return p.y;
                case RevealOrder::AlongAxis: return glm::dot(p - shape.center, shape.normal);
                default: return glm::length(p - shape.center);
            }
        }

        // Density of the finished shape at p, or false if p is not part of it
        static bool sample(const FormationParams& shape, bool fluid, const glm::vec3& p, float& value) {
            if (!fluid && shape.type == FormationType::SPHERE) {
                const float d = glm::length(p - shape.center);
                value = 1.0f - d / shape.radius;
                return d <= shape.radius;
            }
            if (!fluid && shape.type == FormationType::CUBE) {
                const glm::vec3 q = glm::abs(p - shape.center);
                value = 1.0f;
                return q.x <= shape.sizeX * 0.5f && q.y <= shape.sizeY * 0.5f && q.z <= shape.sizeZ * 0.5f;
            }
            value = shape.evaluate(p);
            return value >= (fluid ? -VOXEL_SIZE : -2.0f * VOXEL_SIZE);
        }

        // Runs on a worker thread: pure maths on its own copy of the shape
        static std::vector<Cell> plan(FormationParams shape, bool fluid, RevealOrder order) {
            TRACY_CPU_ZONE("ConstructBuilder::Plan");

            const float reach = shape.getBoundingRadius() + 2.0f * VOXEL_SIZE;
            const glm::ivec3 lo(glm::floor((shape.center - reach) / VOXEL_SIZE));
            const glm::ivec3 hi(glm::floor((shape.center + reach) / VOXEL_SIZE));

            std::vector<Cell> cells;
            for (int x = lo.x; x <= hi.x; ++x)
                for (int y = lo.y; y <= hi.y; ++y)
                    for (int z = lo.z; z <= hi.z; ++z) {
                        const glm::vec3 p = glm::vec3(x, y, z) * VOXEL_SIZE;
                        float value = 0.0f;
                        if (sample(shape, fluid, p, value)) {
                            cells.push_back({x, y, z, value, revealKey(order, shape, p)});
                        }
                    }
            std::stable_sort(cells.begin(), cells.end(),
                             [](const Cell& a, const Cell& b) { return a.key < b.key; });
            return cells;
        }

        // Grid points on chunk borders exist in several chunks: write every copy
        template <typename ChunkManager>
        static void write(ChunkManager* chunks, const Cell& cell, const ConstructPaint& paint,
                          std::vector<ChunkCoord>& touched) {
            TRACY_CPU_ZONE("ConstructBuilder::Write");

            const int g[3] = {cell.x, cell.y, cell.z};
            int first[3], last[3];
            for (int a = 0; a < 3; ++a) {
                last[a] = static_cast<int>(std::floor(static_cast<float>(g[a]) / CHUNK_SIZE));
                first[a] = g[a] == last[a] * CHUNK_SIZE ? last[a] - 1 : last[a];
            }
            for (int cx = first[0]; cx <= last[0]; ++cx)
                for (int cy = first[1]; cy <= last[1]; ++cy)
                    for (int cz = first[2]; cz <= last[2]; ++cz) {
                        const ChunkCoord coord{cx, cy, cz};
                        auto* chunk = chunks->getOrCreateChunk(coord);
                        if (!chunk || !chunk->voxelData) continue;
                        auto& v = chunk->voxels(g[0] - cx * CHUNK_SIZE, g[1] - cy * CHUNK_SIZE,
                                                g[2] - cz * CHUNK_SIZE);
                        if (paint.fluid) {
                            if (v.density >= 0.0f || cell.value <= v.fluidDensity) continue;
                            v.fluidDensity = cell.value;
                            v.color = paint.color;
                            v.material = paint.material;
                            if (cell.value < 0.0f) continue;
                            v.type = 3;
                            v.density = -1.0f;
                            chunk->hasFluid = true;
                        } else {
                            if (cell.value <= v.density) continue;
                            v.density = cell.value;
                            if (cell.value < -1.0f) continue;
                            v.type = paint.type;
                            v.color = paint.color;
                            v.material = paint.material;
                        }
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        if (std::find(touched.begin(), touched.end(), coord) == touched.end()) {
                            touched.push_back(coord);
                        }
                    }
        }
    };
}
