#pragma once
#include <memory>
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <soloud.h>
#include <soloud_wav.h>
#include <string>
#include <array>
#include <unordered_set>
#include <unordered_map>
#include <deque>
#include "rendering/VoxelStructures.h"
#include "rendering/SunBillboard.h"
#include "rendering/VoxelStructures.h"
#include "rendering/Chunk.h"
#include "../../extern/robin_hood.h"
#include "rendering/FixedGridChunkManager.h"
#include "Input/InputActionMap.h"
#include "CharacterController.h"
#include "physics/VoxelPhysicsManager.h"
#include "physics/VoxelCarver.h"
#include "physics/FastCraterCarver.h"
#include "physics/CraterStampBatch.h"
#include <mutex>
#include <memory>
#include "spells/spellCastAsync.h"
#include "rendering/MaterialSystem.h"
#include "../../extern/stb_image.h"
#include "SceneManager.h"
#include "ui/ImGuiLayer.h"
#include "Entities/EnemyManager.h"
#include "physics/DestructibleObject.h"
#include "spells/SpellEffect.h"
#include "rendering/GpuStructsStd430.h"
#include "spells/SpellSystem.h"
#include "MainThreadDispatcher.h"
#include "rendering/ChunkRenderer.h"
#include "Entities/WaveManager.h"
#include "physics/MaterialCollisionPolicy.h"
#include "Sounds/SoundManager.h"
#include "ui/SkillTreeUI.h"
#include "ui/SpellcraftUI.h"
#include "tutorial/Tutorial.h"
#include <future>
#include <chrono>

#undef NEAR
#undef FAR

namespace gl3 {
    enum class SceneId : uint8_t;

    class SceneManager;

    class EnemyManager;

    class Game {
    public:
        ////basics (public):
        Game(int width, int height, const std::string &title);

        virtual ~Game();

        void run();

        GLFWwindow *getWindow() { return window; }

        int getWindowWidth() { return windowWidth; }

        int getWindowHeight() { return windowHeight; }


        gl3::ImGuiLayer &imgui() { return imguiLayer; }

        gl3::ImGuiLayer imguiLayer;

        glm::vec3 getCameraFront() const;

        void createPhysicsMeshData(PhysicsMeshData &out,
                                   const std::vector<glm::vec3> &vertices,
                                   const std::vector<glm::vec3> &normals,
                                   const std::vector<glm::vec3> &colors,
                                   const std::vector<glm::vec2> &uvs,
                                   const std::vector<uint32_t> &flags);
        uint64_t digWormTerrain(const glm::vec3& from, const glm::vec3& to, float radius);

    private:
        ////basics (private):
        static void framebuffer_size_callback(GLFWwindow *window, int width, int height);

        ////Chunk Management:
        //std::unique_ptr<ChunkManager> chunkManager = std::make_unique<ChunkManager>(); // other manager (old)
        std::unique_ptr<FixedGridChunkManager> chunkManager;
        std::unique_ptr<ChunkRenderer> chunkRenderer;

        SpellcraftUI pauseSpellcraftUI;


        bool hasSolidVoxels(const gl3::Chunk &chunk);

    private:
        void markChunkModified(const ChunkCoord &coord);

        void unloadChunk(const ChunkCoord &coord);

        glm::vec3 getChunkMin(const ChunkCoord &coord) const;

        glm::vec3 getChunkMax(const ChunkCoord &coord) const;

        bool isChunkVisible(const ChunkCoord &coord) const;

        MainThreadDispatcher mainDispatcher;


        ////Structs::

        struct Particle {
            glm::vec3 position;
            glm::vec3 velocity;
            float lifetime;
            float radius;     // metaball influence
            unsigned int type;       // 0=water,1=fire,2=smoke...
        };

        // --- Generate planet transforms ---
        struct WorldPlanet {
            glm::vec3 worldPos;
            float radius;
            glm::vec3 color;
            int type = 0;
            int material = 0;
            glm::vec3 halfExtents{0.0f};
        };

        struct Plane {
            glm::vec3 normal;
            float distance;

            Plane() : normal(0, 0, 0), distance(0) {}

            Plane(const glm::vec3 &n, const glm::vec3 &point) {
                normal = glm::normalize(n);
                distance = glm::dot(normal, point);
            }

            float distanceToPoint(const glm::vec3 &point) const {
                return glm::dot(normal, point) - distance;
            }
        };

        struct RayCastResult {
            glm::vec3 hitPosition;
            glm::vec3 hitNormal;
            float distance;
            bool hit;
            uint32_t voxelMat = 0u;
        };

        struct ImpactInstanceGPU {
            glm::vec4 pos_size;      // xyz + size
            glm::vec4 color;         // rgba
            glm::vec4 rot_life_kind; // x=rotation, y=life01, z=kind, w=unused
        };

        struct Frustum {
            Plane planes[6]; // left, right, bottom, top, near, far

            enum PlaneSide {
                LEFT = 0,
                RIGHT = 1,
                BOTTOM = 2,
                TOP = 3,
                NEAR = 4,
                FAR = 5
            };

            // Extract frustum planes from view-projection matrix
            void extractFromMatrix(const glm::mat4 &mvp) {
                // Left plane
                planes[LEFT].normal.x = mvp[0][3] + mvp[0][0];
                planes[LEFT].normal.y = mvp[1][3] + mvp[1][0];
                planes[LEFT].normal.z = mvp[2][3] + mvp[2][0];
                planes[LEFT].distance = mvp[3][3] + mvp[3][0];

                // Right plane
                planes[RIGHT].normal.x = mvp[0][3] - mvp[0][0];
                planes[RIGHT].normal.y = mvp[1][3] - mvp[1][0];
                planes[RIGHT].normal.z = mvp[2][3] - mvp[2][0];
                planes[RIGHT].distance = mvp[3][3] - mvp[3][0];

                // Bottom plane
                planes[BOTTOM].normal.x = mvp[0][3] + mvp[0][1];
                planes[BOTTOM].normal.y = mvp[1][3] + mvp[1][1];
                planes[BOTTOM].normal.z = mvp[2][3] + mvp[2][1];
                planes[BOTTOM].distance = mvp[3][3] + mvp[3][1];

                // Top plane
                planes[TOP].normal.x = mvp[0][3] - mvp[0][1];
                planes[TOP].normal.y = mvp[1][3] - mvp[1][1];
                planes[TOP].normal.z = mvp[2][3] - mvp[2][1];
                planes[TOP].distance = mvp[3][3] - mvp[3][1];

                // Near plane
                planes[NEAR].normal.x = mvp[0][3] + mvp[0][2];
                planes[NEAR].normal.y = mvp[1][3] + mvp[1][2];
                planes[NEAR].normal.z = mvp[2][3] + mvp[2][2];
                planes[NEAR].distance = mvp[3][3] + mvp[3][2];

                // Far plane
                planes[FAR].normal.x = mvp[0][3] - mvp[0][2];
                planes[FAR].normal.y = mvp[1][3] - mvp[1][2];
                planes[FAR].normal.z = mvp[2][3] - mvp[2][2];
                planes[FAR].distance = mvp[3][3] - mvp[3][2];

                // Normalize all planes
                for (int i = 0; i < 6; i++) {
                    float length = glm::length(planes[i].normal);
                    planes[i].normal /= length;
                    planes[i].distance /= length;
                }
            }

            // Test if an AABB is inside the frustum
            bool isAABBVisible(const glm::vec3 &min, const glm::vec3 &max) const {
                for (int i = 0; i < 6; i++) {
                    const Plane &plane = planes[i];

                    // Find the positive vertex (farthest in the direction of the plane normal)
                    glm::vec3 positiveVertex = min;
                    if (plane.normal.x >= 0) positiveVertex.x = max.x;
                    if (plane.normal.y >= 0) positiveVertex.y = max.y;
                    if (plane.normal.z >= 0) positiveVertex.z = max.z;

                    // If the positive vertex is behind the plane, the AABB is not visible
                    if (plane.distanceToPoint(positiveVertex) < 0) {
                        return false;
                    }
                }
                return true;
            }

            // Test if a sphere is inside the frustum
            bool isSphereVisible(const glm::vec3 &center, float radius) const {
                for (int i = 0; i < 6; i++) {
                    const Plane &plane = planes[i];
                    float distance = plane.distanceToPoint(center);
                    if (distance < -radius) {
                        return false;
                    }
                }
                return true;
            }
        };


        //// Spell System
        std::shared_ptr<SpellSystem> spellSystem;
        std::mutex spellApplyMutex;

        // Stable id logging for animated voxels
        std::unordered_map<uint64_t, size_t> animatedVoxelIndexMap;
        uint64_t nextAnimatedVoxelID = 1;

        void createCraterAtPosition(const glm::vec3& worldPos,
                                    const glm::vec3& normal,
                                    float mass,
                                    float normalSpeed,
                                    float bodyRadius);

        void onSpellCollision(gl3::VoxelPhysicsBody *body,
                                    const glm::vec3 &hitPos,
                                    const glm::vec3 &hitNormal,
                                    float impactSpeed);

        void onBodyBodyCollision(gl3::VoxelPhysicsBody *bodyA,
                                 gl3::VoxelPhysicsBody *bodyB,
                                 const glm::vec3 &hitPos,
                                 const glm::vec3 &hitNormal,
                                 float impactSpeed, float normalImpactSpeed);

        void onPlayerBodyCollision(gl3::VoxelPhysicsBody *body,
                                   const glm::vec3 &hitPos,
                                   const glm::vec3 &hitNormal,
                                   float playerSpeed);

        void onEnemyDamage(gl3::VoxelPhysicsBody *body,
                           float damage);

        int estimateAvailableVoxels(const glm::vec3 &center, float radius, std::vector<uint32_t> excludedMaterials,
                                    uint32_t targetType, int maxNeeded);

        static float burn01(float t, float duration);

        void startSpellBurn(gl3::SpellEffect &spell, float radiusWorld, float durationSec);

        void startChunkBurn(gl3::Chunk *chunk, const glm::vec3 &chunkCenterWorld, float radiusWorld, float durationSec);

        void updateChunkBurns(float dt);

        bool isChunkMeshTooSmall(const gl3::Chunk &c, uint32_t vtxThreshold);

        static inline float smooth01(float x) {
            x = glm::clamp(x, 0.0f, 1.0f);
            return x * x * (3.0f - 2.0f * x); // smoothstep(0,1,x)
        }

// Make burn visually clearer: spend more time "not burned", then ramp.
        static inline float burnCurve(float u01) {
            // 0..1 -> hold, then ramp:
            // tweak 0.25 to "delay" start of dissolve, makes it clearer.
            float t = glm::clamp((u01 - 0.25f) / (1.0f - 0.25f), 0.0f, 1.0f);
            return smooth01(t);
        }

        // Precomputed sphere meshes at different LODs
        struct SphereMesh {
            std::vector<glm::vec3> vertices;
            std::vector<glm::vec3> normals;
            std::vector<uint32_t> indices;
            float radius;
        };

        std::unordered_map<int, SphereMesh> sphereMeshCache; // radius -> mesh

        void initSphereMeshCache();

        SphereMesh generateIcosphere(float radius, int subdivisions);

        std::future<glm::vec3> worldGeneration;

        ////Debugging:
        void DisplayFPSCount();

        bool DebugMode1 = false;
        bool DebugMode2 = false;
        int activeDebugMode = 0;

        ////Initialization-Steps
        void setupInput();

        void setupCamera();

        glm::vec3 generateChunks();
        std::vector<WorldPlanet> buildSandboxArenaPlanets() const;
        void renderSandboxPanel();
        void spawnSandboxEnemy(const EnemyArchetype& type);
        void updateTutorial();
        void renderTutorialPanel();
        void spawnTutorialEnemies();
        TutorialSnapshot makeTutorialSnapshot() const;

        void setupVEffects();

        void setupControls();

        void setupPhysics();

        ////Simulation-Steps
        //Physics:
        void updatePhysics();

        void updateDeltaTime();

        //Lighting:
        void rebuildChunkLights(const ChunkCoord &coord);

        uint32_t makeLightID(int cx, int cy, int cz);


        ////Input-Steps
        void update();


        ////Post-Prod Steps?


        ////Rendering-Steps::
        //General Rendering:
    public:
        void renderSkybox();

    private:
        void renderChunks();

        void renderAnimatedVoxels();

        void renderPhysicsFormations();

        void renderEnemies();

        void renderSpellPreview();

        //vertex/frag Shader:
        void ensurePreviewCube();

        void ensurePreviewSphereMesh();

        void ensurePreviewCylinder();

        ResolvedSpellDefinition resolvePlayerSpell(std::size_t slot);

        int heldSpellSlot();

        ////Basic-variables:
        GLFWwindow *window = nullptr;
        int windowWidth = 800, windowHeight = 600;

        Frustum currentFrustum;


        ////Simultation-Variables:
        //Physics-Variables:
        float lastFrameTime = 1.0f / 60;
        float deltaTime = 1.0f / 60;
        float accumulator = 0.1f;
        std::vector<WorldPlanet> CollisionEntities;
        std::vector<Particle> particles;
        int maxParticles = 100;

        //Lighting-Variables:
        const int MAX_LIGHTS = 4; // has to match marching cubes shader
        uint64_t frameCounter = 29; // Frame counter for light update staggering
        std::vector<const gl3::VoxelLight *> flatEmissiveLightList;
        robin_hood::unordered_map<ChunkCoord, std::vector<VoxelLight *>, ChunkCoordHash> lightSpatialHash;

        std::vector<gl3::VoxelLight> mergedEmissiveLightPool;
        float lightingElapsed = 0.0f;
        float lightIndexElapsed = 0.0f;
        float dirtyQueueElapsed = 0.0f;
        float chunkMaintenanceElapsed = 0.0f;
        bool lightIndicesDirty = true;

        //std::unique_ptr<SpellPhysicsManager> spellPhysics;
        std::unique_ptr<VoxelPhysicsManager> voxelPhysics;


        ////Camera-Variables:
        glm::vec3 cameraPos = glm::vec3(0.0f, 0.0f, 50.0f);
        glm::vec2 cameraRotation = glm::vec2(-90.0f, 0.0f); // pitch, yaw
        float smoothedFovSpeed = 0.0f;


        ////Rendering-Variables:
        //Background-Variables:
        GLuint skyboxVAO = 0;
        GLuint skyboxVBO = 0;
        GLuint cubemapTexture = 0;

        GLuint nebulaCubemap = 0;
        GLuint skyboxBakeFBO = 0;
        GLuint skyboxBakeRBO = 0;

        bool skyboxBaked = false;

        // Preview proxy geometry (simple cube fallback)
        GLuint previewCubeVAO = 0;
        GLuint previewCubeVBO = 0;

        GLuint previewSphereVAO = 0;
        GLuint previewSphereVBO = 0;
        GLuint previewSphereEBO = 0;
        GLsizei previewSphereIndexCount = 0;

        GLuint previewCylinderVAO = 0;
        GLuint previewCylinderVBO = 0;
        GLsizei previewCylinderVertexCount = 0;

        // World-Variables:
        const int DIM = CHUNK_SIZE + 2; //Chunk Size with a bit off padding for marching cubes
        size_t voxelCount = DIM * DIM * DIM;
        static constexpr int RenderingRange = 45;
        static constexpr int chunkDist = VOXEL_SIZE * CHUNK_SIZE;
        float lodStep = RenderingRange / 4.0;
        float lodDistance1 = chunkDist * lodStep;
        float lodDistance2 = chunkDist * 2 * lodStep;
        float lodDistance3 = chunkDist * 3 * lodStep;

        //vEffects
        SunBillboard sunBillboards;
        std::vector<SunInstance> emissiveBillboards;
        int emissiveUpdateCounter = 0;
        // Billboard cache control
        static constexpr int BILLBOARD_REFRESH_INTERVAL = 240;
        bool emissiveBillboardsDirty = true;

        void refreshMergedEmissiveBillboards();

        // Post-processing FBO
        GLuint postFBO = 0;
        GLuint postColorTex = 0;   // RGBA16F scene color
        GLuint postDepthTex = 0;   // DEPTH_COMPONENT24/32F scene depth

        // Fullscreen quad/triangle
        GLuint postVAO = 0;
        GLuint postVBO = 0;

        std::unique_ptr<Shader> postShader;

        GLuint postProcessFBO[2] = {0, 0};
        GLuint postProcessColor[2] = {0, 0};

        void initPostFBO();

        void initPostProcessBuffers();

        void CreateFullscreenTriangle(GLuint &vao, GLuint &vbo);

        //Materials:
        gl3::MaterialSystem materials;
        GLuint materialAlbedoArrayTexId = 0;
        GLuint materialNormalArrayTexId = 0;
        GLuint materialRoughArrayTexId = 0;
        GLuint materialAOArrayTexId = 0;
        GLuint materialHeightArrayTexId = 0;

        void fillMaterialTable();

        std::array<float, 64> rough{};
        std::array<float, 64> spec{};
        std::array<float, 64> uvScale{};

        ////Input
        std::unique_ptr<CharacterController> characterController;
        InputManager input;
        InputActionMap actions;


        ////Shader:
        std::unique_ptr<Shader> skyboxShader;
        std::unique_ptr<Shader> skyboxNebulaBakeShader;
        std::unique_ptr<Shader> skyboxRuntimeShader;
        std::unique_ptr<Shader> voxelShader;
        std::unique_ptr<Shader> marchingCubesShader;
        std::unique_ptr<Shader> voxelSplatShader;
        std::unique_ptr<Shader> spellPreviewShader;
        std::unique_ptr<Shader> impactShader;


    public:
        ///Scenes
        void requestSceneChange(SceneId id) { sceneManager.requestChange(id); }
        void setSandboxMode(bool enabled) { sandboxMode = enabled; }
        bool isSandboxMode() const { return sandboxMode; }
        void setTutorialMode(bool enabled) {
            tutorialMode = enabled;
            tutorialStarted = false;
            tutorialEnemiesSpawned = false;
        }
        bool isTutorialMode() const { return tutorialMode; }

        bool isGameplayInitialized() const { return gameplayInitialized; }

        float tickGameplayPreload();

        const std::string &getGameplayPreloadStageName() const { return preloadStageName; }

        void updateGameplayFrame();

        void renderGameplayFrame();

    private:

        SceneManager sceneManager{*this};

        bool gameplayInitialized = false;

        enum class PreloadStage : uint8_t {
            NotStarted,

            // immutable
            Boot_Skybox,
            Boot_Nebula,
            Boot_PostProcessor,
            Boot_SSBOs,
            Boot_Materials,
            Boot_MaterialsWaiting,
            Boot_MaterialsFailed,
            Boot_Assets,
            Boot_VEffects,

            // mutable
            Run_Physics,
            Run_SpellSystem,
            Run_Controls,
            Run_Input,
            Run_World,
            Run_WorldWaiting,
            Run_WorldFailed,
            Run_SpawnMeshes,
            Run_SpawnMeshesWaiting,
            Run_Camera,
            Run_Lighting,

            Done
        };


        PreloadStage preloadStage = PreloadStage::NotStarted;
        std::string preloadStageName;

        bool bootLoaded = false;
        bool needsNewRun = true;
        bool doNewRun = true;

        void markNeedsNewRun() { needsNewRun = true; }

        void clearWorldAndGameplayObjects();

        ////helper functions:
        RayCastResult rayCastFromCamera(float maxDistance = 1000.0f);

        glm::vec3 calculateNormalAt(Chunk *chunk, const glm::ivec3 &pos);

        float sampleDensityAtWorld(const glm::vec3 &worldPos) const;

        float sampleFluidDensityAtWorld(const glm::vec3 &worldPos) const;

        glm::vec3 sampleNormalAtWorld(const glm::vec3 &worldPos) const;

        void updateCamera();

        void createNoiseTexture();

        void createNebulaCubemap(int size);

    public:
        static uint8_t sampleTypeAtWorld(FixedGridChunkManager *chunkManager, const glm::vec3 &worldPos);

        static uint32_t sampleMaterialAtWorld(FixedGridChunkManager *chunkManager, const glm::vec3 &worldPos);

        void beginGameplayPreload(bool newRun);

        void bakeNebulaCubemap(int size);

        void setupSkybox();

        float getPlayerHealth() const { return playerHealth; }

        float getPlayerMaxHealth() const { return playerMaxHealth; }

        void setPlayerHealth(float h) { playerHealth = glm::clamp(h, 0.0f, playerMaxHealth); }

        void setPlayerMaxHealth(float h) {
            playerMaxHealth = glm::max(1.0f, h);
            playerHealth = glm::min(playerHealth, playerMaxHealth);
        }

        struct DamageInstance {
            float amount;
            glm::vec3 worldPosition;
            float time;
            float duration;
        };

        std::vector<DamageInstance> playerDamageInstances;
        std::vector<DamageInstance> playerDamageFeedback;
        float maxDamagePerTimeframe = 20.0f;
        float damageTimeframe = 0.0125f;
        float damageTimer = 0;
        bool playerSharpContactActive = false;

        void registerPlayerDamage(const DamageInstance &d) {
            playerDamageInstances.push_back(d);

            DamageInstance feedback = d;

            feedback.time = glfwGetTime();
            feedback.duration = 0.5f;

            playerDamageFeedback.push_back(feedback);
        }

        enum PlayerMode{
            NORMAL = 0,
            GODMODE = 1,
            GHOST = 2,
            REDUCED_DAMAGE = 3
        };

        PlayerMode currentPlayerMode = PlayerMode::NORMAL;

        void applyPlayerDamage() {
            float sum = 0;
            if(currentPlayerMode == PlayerMode::GODMODE|| currentPlayerMode == PlayerMode::GHOST)
            {
                playerDamageInstances.clear();
            }

            for (auto &damageInstance: playerDamageInstances) {
                sum += damageInstance.amount;
            }

            if (skillTree.GetPage(3).skills[2].level > 0 &&
                sampleMaterialAtWorld(chunkManager.get(), characterController->getPosition()) == 6u) {
                sum /= 2.0f;
            }

            playerDamageInstances.clear();

            if(currentPlayerMode == PlayerMode::REDUCED_DAMAGE)
            {
                sum /= 10.0f;
            }

            if (sum > maxDamagePerTimeframe) {
                setPlayerHealth(maxDamagePerTimeframe);
            } else {
                setPlayerHealth(getPlayerHealth() - sum);
            }
        }

        bool isPaused() const { return paused; }

        void setPaused(bool p);

        void togglePaused();

        void renderGameplayUI();

        void renderWaveModeUI();

        void renderCenteredTopText(const std::string &text);

        void renderProgressBar(const char *label, float progress, const char *overlay);

        void renderHuntUI();

        void renderPreparationUI();

        void renderInfectionUI();

        void renderDestructionUI();

        void renderDefenseUI();

        void renderMiningUI();

        void renderSurvivalUI();

        void renderUpgradeSelectionUI();


        void spawnEnemyLaunchSphere(const glm::vec3 &start,
                                    const glm::vec3 &target,
                                    float radiusWorld,
                                    float speedWorld,
                                    glm::vec3 color, int material);


        ///V-Effects::
        struct ImpactParticle {
            glm::vec3 position = glm::vec3(0.0f);
            glm::vec3 velocity = glm::vec3(0.0f);
            glm::vec4 color = glm::vec4(1.0f);
            float age = 0.0f;
            float lifetime = 1.0f;
            float startSize = 0.25f;
            float endSize = 2.0f;
            float rotation = 0.0f;
            float rotationSpeed = 0.0f;
            uint32_t kind = 0; // 0 smoke, 1 flash, 2 debris glow etc.
            bool active = true;
        };

        enum class ImpactSizeClass : uint8_t {
            Small,
            Medium,
            Large
        };

        std::vector<ImpactParticle> impactParticles;

        GLuint impactQuadVAO = 0;
        GLuint impactQuadVBO = 0;

        void setupImpactEffects();

        void ensureImpactQuad();

        void updateImpactEffects(float dt);

        void renderImpactEffects();

        void spawnImpactEffect(const glm::vec3 &hitPos,
                               const glm::vec3 &hitNormal,
                               float impactSpeed,
                               float removedVoxelEstimate,
                               const glm::vec3 &tint = glm::vec3(0.45f, 0.45f, 0.45f));

        void spawnImpactPresetSmall(const glm::vec3 &hitPos,
                                    const glm::vec3 &hitNormal,
                                    float strength01,
                                    const glm::vec3 &tint);

        void spawnImpactPresetMedium(const glm::vec3 &hitPos,
                                     const glm::vec3 &hitNormal,
                                     float strength01,
                                     const glm::vec3 &tint);

        void spawnImpactPresetLarge(const glm::vec3 &hitPos,
                                    const glm::vec3 &hitNormal,
                                    float strength01,
                                    const glm::vec3 &tint);


    private:
        glm::vec2 getMouseDelta();

        glm::dvec2 previousMousePos = glm::dvec2(0.0, 0.0);
        bool hasPreviousMousePos = false;
        float playerMaxHealth = 100.0f;
        float playerHealth = 100.0f;

        std::unique_ptr<EnemyManager> enemyManager;

        bool paused = false;
        int activeSpellMat = 0;


        std::vector<DrawArraysIndirectCommand> visibleDrawCmds;
        std::vector<Chunk*> visibleSlots;

        void setupSpellContext();

        glm::vec3 getCameraUp() const;

        glm::vec3 cameraForward{0.0f, 0.0f, -1.0f};
        glm::vec3 cameraUp{0.0f, 1.0f, 0.0f};
        glm::vec3 cameraRight{1.0f, 0.0f, 0.0f};

        const float cameraSensitivity = 0.075f;

        std::unique_ptr<Shader> speedLinesShader;
        bool enableSpeedLines = true;
        float speedLinesIntensity = 1.0f;

        std::unique_ptr<Shader> damageShader;

        void initSpeedLinesShader();

        bool renderSpeedLines(GLuint inputTexture, GLuint destinationFBO);

        void renderSpellHeatTrails();

        std::unique_ptr<Shader> spellHeatTrailShader;
        GLuint spellHeatTrailVAO = 0;

        WaveManager waveManager;
        bool sandboxMode = false;
        bool tutorialMode = false;
        bool tutorialStarted = false;
        bool tutorialEnemiesSpawned = false;
        uint32_t castCount = 0;
        Tutorial tutorial;

        void alignCameraRollToUp(const glm::vec3 &targetUp, float dt);

        void appendSpellBillboards(std::vector<SunInstance> &out);

        GLuint impactInstanceVBO = 0;
        std::vector<ImpactInstanceGPU> impactInstancesCPU;
        static constexpr size_t kMaxImpactInstances = 4096;
        GLuint impactNoiseTexId = 0;

        void createImpactNoiseTexture();

        void initImpactInstancing();

        CollisionDecision
        decideCollisionResponse(const VoxelPhysicsBody &self, const VoxelPhysicsBody *other, const glm::vec3 &hitPos,
                                const glm::vec3 &hitNormal, float impactSpeed) const;

        std::vector<MaterialCollisionRule> materialRules;

        void initMaterialRules();

        enum class PauseSubmenu {
            Main,
            Settings,
            SkillTree,
            Spellcraft,
            SandboxOptions,
            TutorialOptions,
            Cheats
        };

        void applyMaterial9BurnAlongSegment(const glm::vec3 &from, const glm::vec3 &to, float radius);

        void initFluidFBO();

        bool isPointInsideFluid(const glm::vec3 &worldPos) const;

        GLuint fluidFBO = 0;
        GLuint fluidColorTex = 0;
        GLuint fluidDepthTex = 0;
        GLuint fluidThicknessTex = 0;
        std::vector<uint32_t> visibleFluidSlots;

        bool chunkHasFluid(const Chunk &chunk);

        void renderFluids();

        glm::vec3 sampleFluidColorAtWorld(const glm::vec3 &worldPos) const;

        std::unique_ptr<Shader> fluidShader;
        GLuint compositeFBO = 0;
        GLuint compositeColorTex = 0;

        const char *lastHoveredButton = nullptr;

        const float nearPlane = 0.1f;
        const float farPlane = (RenderingRange-2)*CHUNK_SIZE*VOXEL_SIZE;

        SkillTreeUI skillTree;
        int selectedSkillPage = 0;

        int currentMaxCalcPerFrame = 20;
        const int kMinCalcPerFrame = 20;
        const int kMaxCalcPerFrame = 200;
        float smoothedFrameTimeMs = 13.3f;

        SpellcraftLoadout spellcraftLoadout = [] {
            SpellcraftLoadout loadout{};

            loadout[0].shape = SpellShape::Cube;
            loadout[0].motion = SpellMotion::Static;
            loadout[0].scale = 20.0f;
            loadout[0].targeting = TargetingType::FixedDistance;
            loadout[0].targetDistance = 500.0f;

            loadout[1].shape = SpellShape::Spear;
            loadout[1].motion = SpellMotion::Projectile;

            loadout[2].shape = SpellShape::HollowSphere;
            loadout[2].motion = SpellMotion::Static;
            loadout[2].scale = 30.0f;
            loadout[2].targeting = TargetingType::PlayerPosition;

            return loadout;
        }();

        std::vector<ChunkCoord> preloadMeshChunks;
        std::size_t preloadMeshIndex = 0;
        GLsync preloadMeshFence = nullptr;

    public:
        SkillTreeUI getSkillTree();

        void convertWorldToMaterial(const glm::vec3 &center, float radius, uint32_t material);

        int consumeWorldOfMaterial(const glm::vec3 &center, float radius, uint32_t material);

        void convertSolidWorldToMaterial(const glm::vec3 &center, float radius, uint32_t material);

        void convertWorldToType(const glm::vec3 &center, float radius, uint32_t type, float strength);

        void convertSolidWorldToType(const glm::vec3 &center, float radius, uint32_t type);

        enum class DisplayMode {
            Fullscreen = 0,
            Windowed = 1,
            Borderless = 2
        };

        struct ResolutionOption {
            int w, h;
            const char *label;
        };

        struct GameSettings {
            float sensitivity = 0.70f;
            float masterVolume = 1.0f;
            float sfxVolume = 1.0f;
            float musicVolume = 0.8f;
            float gamma = 1.0f;
            float brightness = 1.0f;
            float fov = 1.0f;
            DisplayMode displayMode = DisplayMode::Borderless;
            int resolutionIndex = 3;
        };

        PauseSubmenu pauseSubmenu = PauseSubmenu::Main;
        GameSettings settings;
        std::vector<ResolutionOption> commonResolutions = {
                {1280, 720,  "1280x720 (HD)"},
                {1600, 900,  "1600x900"},
                {1920, 1080, "1920x1080 (FHD)"},
                {1920, 1200, "1920x1200 (HD)"},
                {2560, 1440, "2560x1440 (QHD)"},
                {3840, 2160, "3840x2160 (4K)"},
                {2560, 1080, "2560x1080 (UW FHD)"},
                {3440, 1440, "3440x1440 (UW QHD)"},
                {3840, 1600, "3840x1600 (UW+)"},
                {5120, 1440, "5120x1440 (Super UW)"}
        };

        void applyDisplaySettings();

        void applyAudioSettings();
        //void applyVisualSettings();

        void pickResolutionFromNativeMonitor(bool applyNow);

        int findBestResolutionIndexForMonitor(GLFWmonitor *monitor) const;

        struct SpellModifiers {
            float radius = 1.0f;
            float range = 1.0f;
            float materialCost = 1.0f;
        };

        SpellcraftLoadout& getSpellcraftLoadout() {
            return spellcraftLoadout;
        }

        void initCompositeFBO();

        void renderTextureToScreen(GLuint textureID);

        void updatePlayerAudio();

        bool initAudio();

        bool renderDamageFeedback(GLuint sceneTexture, GLuint destinationFBO);

        void beginPostProcess(GLuint destinationFBO);

        int mineSolidWorld(const glm::vec3 &center, float radius);

        const char *materialToString(uint32_t material, uint8_t type = 1);

        void convertEmptyWorldToMaterial(const glm::vec3 &center, float radius, uint32_t material);

        void convertEmptyWorldToType(const glm::vec3 &center, float radius, uint32_t type);

        bool shouldKeepChunkResident(int cx, int cy, int cz, const glm::vec3 &cameraFront, float renderRadius) const;


        void updateAdaptiveChunkBudget(float rawDeltaTime);

        void updateChunkLODs();

        void resetGameplayClock() {
            lastFrameTime = static_cast<float>(glfwGetTime());
            deltaTime = 0.0f;
        }

        void renderHudCard(const char* title, const char* body, const char* hint);

        void renderWorldBorder(const glm::mat4& projectionView, const glm::vec3& playerPos);
    };
}