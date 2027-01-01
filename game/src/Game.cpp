#include "Game.h"
#include <stdexcept>
#include <random>
#include <iostream>
#include <map>
#include <set>
#include <tuple>
#include "Assets.h"
#include "rendering/Shader.h"
#include "rendering/marchingTables.h"
#include "rendering/SunBillboard.h"
#include <tracy/Tracy.hpp>
#include <cstdint>
#include "rendering/GpuStructsStd430.h"
#include "tracy/TracyOpenGL.hpp"
#include "scenes/MainMenuScene.h"
#include "scenes/GameplayScene.h"
#include "scenes/LoadingScene.h"
#include "scenes/GameOverScene.h"
#include <imgui.h>
#include "Entities/EnemyManager.h"
#include "Entities/LocalMarchingCubes.h"
#include "physics/MaterialCollisionPolicy.h"
#include "physics/Penetration.h"
#include "rendering/SpellVfx.h"
#include "Input/KeyBindings.h"
#include "ui/SpellHud.h"

#ifndef TRACY_GPU_ENABLED
#define TRACY_CPU_ZONE(nameStr) ZoneScopedN(nameStr)
#define TRACY_GPU_ZONE(nameStr) TracyGpuZone(nameStr)
#endif
namespace gl3 {

    static SpellVfx spellVfx;
    static KeyBindings keyBindings;

    static glm::vec3 spellEffectColor(SpellReaction reaction) {
        switch (reaction) {
            case SpellReaction::DamageBurst: return {1.0f, 0.15f, 0.35f};   // red
            case SpellReaction::Explosion:   return {1.0f, 0.5f, 0.08f};    // orange
            case SpellReaction::Convert:     return {0.15f, 0.8f, 1.0f};    // cyan
            case SpellReaction::Expand:      return {0.25f, 1.0f, 0.35f};   // green
            case SpellReaction::Cast:        return {0.7f, 0.35f, 1.0f};    // violet
            default:                         return {0.9f, 0.9f, 0.9f};
        }
    }

////-----Basics---------------------------------------------------------------------------------------------------------------------------------

    static float calculateImpactPower(float mass, float normalSpeed) {
        if (mass <= 0.0f || normalSpeed < 15.0f) {
            return 0.0f;
        }

        const float massScale = std::sqrt(mass / 250.0f);
        const float speedScale = std::pow(normalSpeed / 600.0f, 1.5f);

        return glm::min(massScale * speedScale, 8.0f);
    }

    void Game::ensurePreviewCube() {
        if (previewCubeVAO != 0) return;

        // positions+dummy normals, 36 verts
        const float cubeVerts[] = {
                // pos                normal
                -0.5f,-0.5f,-0.5f,   0,0,1,  0.5f,-0.5f,-0.5f,   0,0,1,  0.5f, 0.5f,-0.5f,   0,0,1,
                0.5f, 0.5f,-0.5f,   0,0,1, -0.5f, 0.5f,-0.5f,   0,0,1, -0.5f,-0.5f,-0.5f,   0,0,1,

                -0.5f,-0.5f, 0.5f,   0,0,1,  0.5f,-0.5f, 0.5f,   0,0,1,  0.5f, 0.5f, 0.5f,   0,0,1,
                0.5f, 0.5f, 0.5f,   0,0,1, -0.5f, 0.5f, 0.5f,   0,0,1, -0.5f,-0.5f, 0.5f,   0,0,1,

                -0.5f, 0.5f, 0.5f,   0,0,1, -0.5f, 0.5f,-0.5f,   0,0,1, -0.5f,-0.5f,-0.5f,   0,0,1,
                -0.5f,-0.5f,-0.5f,   0,0,1, -0.5f,-0.5f, 0.5f,   0,0,1, -0.5f, 0.5f, 0.5f,   0,0,1,

                0.5f, 0.5f, 0.5f,   0,0,1,  0.5f, 0.5f,-0.5f,   0,0,1,  0.5f,-0.5f,-0.5f,   0,0,1,
                0.5f,-0.5f,-0.5f,   0,0,1,  0.5f,-0.5f, 0.5f,   0,0,1,  0.5f, 0.5f, 0.5f,   0,0,1,

                -0.5f,-0.5f,-0.5f,   0,0,1,  0.5f,-0.5f,-0.5f,   0,0,1,  0.5f,-0.5f, 0.5f,   0,0,1,
                0.5f,-0.5f, 0.5f,   0,0,1, -0.5f,-0.5f, 0.5f,   0,0,1, -0.5f,-0.5f,-0.5f,   0,0,1,

                -0.5f, 0.5f,-0.5f,   0,0,1,  0.5f, 0.5f,-0.5f,   0,0,1,  0.5f, 0.5f, 0.5f,   0,0,1,
                0.5f, 0.5f, 0.5f,   0,0,1, -0.5f, 0.5f, 0.5f,   0,0,1, -0.5f, 0.5f,-0.5f,   0,0,1
        };

        glGenVertexArrays(1, &previewCubeVAO);
        glGenBuffers(1, &previewCubeVBO);

        glBindVertexArray(previewCubeVAO);
        glBindBuffer(GL_ARRAY_BUFFER, previewCubeVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(cubeVerts), cubeVerts, GL_STATIC_DRAW);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);

        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));

        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }
    void Game::ensurePreviewSphereMesh() {
        if (previewSphereVAO != 0) return;

        // Pick any sphere mesh from cache (we just need topology; we scale in model)
        if (sphereMeshCache.empty()) {
            std::cerr << "ensurePreviewSphereMesh: sphereMeshCache is empty\n";
            return;
        }

        const SphereMesh& m = sphereMeshCache.begin()->second;

        // Interleave pos+normal for your shader layout (loc0 pos, loc1 normal)
        struct PVN { glm::vec3 p; glm::vec3 n; };
        std::vector<PVN> vtx;
        vtx.reserve(m.vertices.size());
        for (size_t i = 0; i < m.vertices.size(); ++i) {
            vtx.push_back({ m.vertices[i] / m.radius, m.normals[i] });
        }

        glGenVertexArrays(1, &previewSphereVAO);
        glGenBuffers(1, &previewSphereVBO);
        glGenBuffers(1, &previewSphereEBO);

        glBindVertexArray(previewSphereVAO);

        glBindBuffer(GL_ARRAY_BUFFER, previewSphereVBO);
        glBufferData(GL_ARRAY_BUFFER, vtx.size() * sizeof(PVN), vtx.data(), GL_STATIC_DRAW);

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, previewSphereEBO);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, m.indices.size() * sizeof(uint32_t), m.indices.data(), GL_STATIC_DRAW);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(PVN), (void*)offsetof(PVN, p));

        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(PVN), (void*)offsetof(PVN, n));

        glBindVertexArray(0);

        previewSphereIndexCount = (GLsizei)m.indices.size();
    }

    void Game::ensurePreviewCylinder() {
        if (previewCylinderVAO) return;

        std::vector<glm::vec3> vertices;

        constexpr int segments = 32;
        constexpr float pi = 3.14159265359f;

        for (int i = 0; i < segments; ++i) {
            const float a = 2.0f * pi * i / segments;
            const float b = 2.0f * pi * (i + 1) / segments;

            const glm::vec3 a0(
                    std::cos(a),
                    -0.5f,
                    std::sin(a)
            );

            const glm::vec3 a1(a0.x, 0.5f, a0.z);

            const glm::vec3 b0(
                    std::cos(b),
                    -0.5f,
                    std::sin(b)
            );

            const glm::vec3 b1(b0.x, 0.5f, b0.z);

            vertices.insert(
                    vertices.end(),
                    {
                            a0, b0, b1,
                            a0, b1, a1,
                            glm::vec3(0, -0.5f, 0), b0, a0,
                            glm::vec3(0, 0.5f, 0), a1, b1
                    }
            );
        }

        previewCylinderVertexCount =
                static_cast<GLsizei>(vertices.size());

        glGenVertexArrays(1, &previewCylinderVAO);
        glGenBuffers(1, &previewCylinderVBO);

        glBindVertexArray(previewCylinderVAO);
        glBindBuffer(GL_ARRAY_BUFFER, previewCylinderVBO);

        glBufferData(
                GL_ARRAY_BUFFER,
                vertices.size() * sizeof(glm::vec3),
                vertices.data(),
                GL_STATIC_DRAW
        );

        glEnableVertexAttribArray(0);

        glVertexAttribPointer(
                0,
                3,
                GL_FLOAT,
                GL_FALSE,
                sizeof(glm::vec3),
                nullptr
        );

        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    void Game::framebuffer_size_callback(GLFWwindow *window, int width, int height) {
        if (height == 0) height = 1; // prevent divide-by-zero
        glViewport(0, 0, width, height);

        Game *game = static_cast<Game *>(glfwGetWindowUserPointer(window));
        if (game) {
            game->windowWidth = width;
            game->windowHeight = height;
            game->initPostFBO();
            game->initFluidFBO();
            game->initCompositeFBO();
        }
    }


    Game::Game(int width, int height, const std::string &title)
            : windowWidth(width),
              windowHeight(height),
              cameraPos(0.0f, 0.0f, 35.0f),
              cameraRotation(-90.0f, 0.0f)
            {
        //Window Setup
        windowWidth = width;
        windowHeight = height;

        if (!glfwInit()) {
            throw std::runtime_error("Failed to initialize glfw");
        }

        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);

        window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
        if (window == nullptr) {
            throw std::runtime_error("Failed to create window");
        }

        glfwMakeContextCurrent(window);

        gladLoadGLLoader((GLADloadproc) glfwGetProcAddress);
        std::cout << "GL_VERSION: " << (const char *) glGetString(GL_VERSION) << std::endl;
        std::cout << "GLSL_VERSION: " << (const char *) glGetString(GL_SHADING_LANGUAGE_VERSION) << std::endl;


        glfwSetWindowUserPointer(window, this);
        glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);

        chunkManager = std::make_unique<FixedGridChunkManager>(WORLD_RADIUS_CHUNKS);
        chunkRenderer = std::make_unique<ChunkRenderer>(chunkManager.get());
        chunkRenderer->initialize();

        //UI Setup
        imguiLayer.init(window, "#version 460");

        //Shader Setup
        skyboxRuntimeShader = std::make_unique<Shader>("shaders/skybox.vert", "shaders/skybox_runtime.frag");
        voxelShader = std::make_unique<Shader>("shaders/voxel.vert", "shaders/voxel.frag");
        fluidShader = std::make_unique<Shader>("shaders/fluid_voxel.vert", "shaders/fluid_voxel.frag");
        marchingCubesShader = std::make_unique<Shader>("shaders/marching_cubes.comp");
        spellPreviewShader = std::make_unique<Shader>("shaders/spell_prev.vert", "shaders/spell_prev.frag");
        postShader = std::make_unique<Shader>("shaders/post_fullscreen.vert", "shaders/post_fog_glow.frag");
        damageShader = std::make_unique<Shader>("shaders/speedlines.vert", "shaders/damage.frag");

        //SceneManager Setup
        sceneManager.registerScene(SceneId::MainMenu, std::make_unique<MainMenuScene>());
        sceneManager.registerScene(SceneId::Gameplay, std::make_unique<GameplayScene>());
        sceneManager.registerScene(SceneId::Loading, std::make_unique<LoadingScene>());
        sceneManager.registerScene(SceneId::GameOver, std::make_unique<GameOverScene>());

        sceneManager.requestChange(SceneId::MainMenu);
        sceneManager.applyPendingChange();
        applyDisplaySettings();
        //pickResolutionFromNativeMonitor(true);

        //init Music:
        g_SoundManager.init();
        initAudio();

        SoLoud::handle musicHandle = g_SoundManager.playMusic(SoundID::MainMenuTheme, true, 1.0f);

        skillTree.SetMainMenuCallback([&]() {
            g_SoundManager.playSound(SoundID::MenuClose, 1.0f, 1.0f);
            pauseSubmenu = PauseSubmenu::Main;
        });

            }



    Game::~Game() {
        if (previewCubeVAO) glDeleteVertexArrays(1, &previewCubeVAO);
        if (previewCubeVBO) glDeleteBuffers(1, &previewCubeVBO);
        if (previewSphereVAO) glDeleteVertexArrays(1, &previewSphereVAO);
        if (previewSphereVBO) glDeleteBuffers(1, &previewSphereVBO);
        if (previewSphereEBO) glDeleteBuffers(1, &previewSphereEBO);
        if (previewCylinderVAO) glDeleteVertexArrays(1, &previewCylinderVAO);
        if (previewCylinderVBO) glDeleteBuffers(1, &previewCylinderVBO);
        if (preloadMeshFence) {
            glDeleteSync(preloadMeshFence);
            preloadMeshFence = nullptr;
        }
        if (worldGeneration.valid()) {
            worldGeneration.wait();
        }
        imguiLayer.shutdown();

        spellHeatTrailShader.reset();

        if (spellHeatTrailVAO) {
            glDeleteVertexArrays(1, &spellHeatTrailVAO);
        }

        if (impactNoiseTexId != 0) {
            glDeleteTextures(1, &impactNoiseTexId);
            impactNoiseTexId = 0;
        }
        if (materialAlbedoArrayTexId != 0) {
            glDeleteTextures(1, &materialAlbedoArrayTexId);
            materialAlbedoArrayTexId = 0;
        }
        if (materialHeightArrayTexId != 0) {
            glDeleteTextures(1, &materialHeightArrayTexId);
            materialHeightArrayTexId = 0;
        }
        if (materialAOArrayTexId != 0) {
            glDeleteTextures(1, &materialAOArrayTexId);
            materialAOArrayTexId = 0;
        }
        if (materialNormalArrayTexId != 0) {
            glDeleteTextures(1, &materialNormalArrayTexId);
            materialNormalArrayTexId = 0;
        }
        if (materialRoughArrayTexId != 0) {
            glDeleteTextures(1, &materialRoughArrayTexId);
            materialRoughArrayTexId = 0;
        }
        g_SoundManager.shutdown();
        glfwTerminate();
    }

    void Game::fillMaterialTable()
    {
        using MS = gl3::MaterialSystem;
        constexpr int M = MS::kMaxMaterials;

        // One path per material id (empty string = use fallback layer)
        std::array<std::string, M> albedoPaths{};
        std::array<std::string, M> normalPaths{};
        std::array<std::string, M> roughPaths{};
        std::array<std::string, M> aoPaths{};
        std::array<std::string, M> heightPaths{};

        albedoPaths[0] = gl3::resolveAssetPath("textures/marble_rock_03_diff_4k.jpg").string();
        normalPaths[0] = gl3::resolveAssetPath("textures/marble_rock_03_nor_gl_4k.png").string();
        roughPaths[0]  = gl3::resolveAssetPath("textures/marble_rock_03_rough_4k.png").string();
        heightPaths[0] = gl3::resolveAssetPath("textures/marble_rock_03_disp_4k.png").string();

        albedoPaths[1] = gl3::resolveAssetPath("textures/ground_0035_color_1k.jpg").string();
        aoPaths[1] = gl3::resolveAssetPath("textures/ground_0035_ao_1k.jpg").string();
        normalPaths[1] = gl3::resolveAssetPath("textures/ground_0035_normal_opengl_1k.png").string();
        roughPaths[1] = gl3::resolveAssetPath("textures/ground_0035_roughness_1k.jpg").string();
        heightPaths[1] = gl3::resolveAssetPath("textures/ground_0035_height_1k.png").string();

        albedoPaths[2] = gl3::resolveAssetPath("textures/sand/ground_0024_color_1k.jpg").string();
        normalPaths[2] = gl3::resolveAssetPath("textures/sand/ground_0024_normal_opengl_1k.png").string();
        roughPaths[2]  = gl3::resolveAssetPath("textures/sand/ground_0024_roughness_1k.jpg").string();
        aoPaths[2] = gl3::resolveAssetPath("textures/sand/ground_0024_ao_1k.jpg").string();;
        heightPaths[2] = gl3::resolveAssetPath("textures/sand/ground_0024_height_1k.png").string();

        albedoPaths[3] = gl3::resolveAssetPath("textures/rock_0001_color_1k.jpg").string();
        normalPaths[3] = gl3::resolveAssetPath("textures/rock_0001_normal_opengl_1k.png").string();
        roughPaths[3]  = gl3::resolveAssetPath("textures/rock_0001_roughness_1k.jpg").string();
        //aoPaths[3] = gl3::resolveAssetPath("textures/rock_0001_ao_1k.jpg").string();;
        heightPaths[3] = gl3::resolveAssetPath("textures/rock_0001_height_1k.png").string();

        //albedoPaths[2] = gl3::resolveAssetPath("textures/aerial_rocks_04_diff_4k.jpg").string();
        //normalPaths[2] = gl3::resolveAssetPath("textures/aerial_rocks_04_nor_gl_4k.png").string();
        //roughPaths[2]  = gl3::resolveAssetPath("textures/aerial_rocks_04_rough_4k.jpg").string();
        //heightPaths[2] = gl3::resolveAssetPath("textures/aerial_rocks_04_disp_4k.png").string();

        //albedoPaths[3] = gl3::resolveAssetPath("textures/aerial_rocks_02_diff_4k.jpg").string();
        //normalPaths[3] = gl3::resolveAssetPath("textures/aerial_rocks_02_nor_gl_4k.png").string();
        //roughPaths[3]  = gl3::resolveAssetPath("textures/aerial_rocks_02_rough_4k.jpg").string();
        //heightPaths[3] = gl3::resolveAssetPath("textures/aerial_rocks_02_disp_4k.png").string();

        albedoPaths[4] = gl3::resolveAssetPath("textures/metal/metal_0081_color_1k_edited.jpg").string();
        normalPaths[4] = gl3::resolveAssetPath("textures/metal/metal_0081_normal_opengl_1k.png").string();
        roughPaths[4]  = gl3::resolveAssetPath("textures/metal/metal_0081_roughness_1k.jpg").string();
        aoPaths[4] = gl3::resolveAssetPath("textures/metal/metal_0081_ao_1k.jpg").string();;
        heightPaths[4] = gl3::resolveAssetPath("textures/metal/metal_0081_height_1k.png").string();

        //albedoPaths[4] = gl3::resolveAssetPath("textures/cobble.jpg").string();

        albedoPaths[5] = gl3::resolveAssetPath("textures/ice/others_0002_color_1k.jpg").string();
        normalPaths[5] = gl3::resolveAssetPath("textures/ice/others_0002_normal_opengl_1k.png").string();
        roughPaths[5]  = gl3::resolveAssetPath("textures/ice/others_0002_roughness_1k.jpg").string();
        aoPaths[5] = gl3::resolveAssetPath("textures/ice/others_0002_ao_1k.jpg").string();;
        heightPaths[5] = gl3::resolveAssetPath("textures/ice/others_0002_height_1k.png").string();

        albedoPaths[6] = gl3::resolveAssetPath("textures/crystal/ground_0025_color_1k_edited.jpg").string();
        normalPaths[6] = gl3::resolveAssetPath("textures/crystal/ground_0025_normal_opengl_1k.png").string();
        aoPaths[6] = gl3::resolveAssetPath("textures/crystal/ground_0025_ao_1k.jpg").string();;
        roughPaths[6]  = gl3::resolveAssetPath("textures/crystal/ground_0025_roughness_1k.jpg").string();
        heightPaths[6] = gl3::resolveAssetPath("textures/crystal/ground_0025_height_1k.png").string();

        //albedoPaths[6] = gl3::resolveAssetPath("textures/water.png").string();

        albedoPaths[7] = gl3::resolveAssetPath("textures/flesh/flesh.jpg").string();
        normalPaths[7] = gl3::resolveAssetPath("textures/flesh/flesh_normal_opengl_1k.png").string();
        roughPaths[7]  = gl3::resolveAssetPath("textures/flesh/flesh_roughness_1k.jpg").string();
        aoPaths[7] = gl3::resolveAssetPath("textures/flesh/flesh_ao_1k.jpg").string();;
        heightPaths[7] = gl3::resolveAssetPath("textures/flesh/flesh_height_1k.png").string();

        albedoPaths[8] = gl3::resolveAssetPath("textures/EyeMaterial_new.png").string();

        albedoPaths[9] = gl3::resolveAssetPath("textures/lava.jpg").string();
        normalPaths[9] = gl3::resolveAssetPath("textures/lava_NormalGL.jpg").string();
        roughPaths[9] = gl3::resolveAssetPath("textures/lava_Roughness.jpg").string();
        heightPaths[9] = gl3::resolveAssetPath("textures/lava_Displacement.jpg").string();

        ///Fluid-Materials
        albedoPaths[10] = gl3::resolveAssetPath("textures/marble_rock_03_diff_4k.jpg").string();
        normalPaths[10] = gl3::resolveAssetPath("textures/marble_rock_03_nor_gl_4k.png").string();
        roughPaths[10]  = gl3::resolveAssetPath("textures/marble_rock_03_rough_4k.png").string();
        heightPaths[10] = gl3::resolveAssetPath("textures/marble_rock_03_disp_4k.png").string();

        albedoPaths[11] = gl3::resolveAssetPath("textures/ground_0035_color_1k.jpg").string();
        aoPaths[11] = gl3::resolveAssetPath("textures/ground_0035_ao_1k.jpg").string();
        normalPaths[11] = gl3::resolveAssetPath("textures/ground_0035_normal_opengl_1k.png").string();
        roughPaths[11] = gl3::resolveAssetPath("textures/ground_0035_roughness_1k.jpg").string();
        heightPaths[11] = gl3::resolveAssetPath("textures/ground_0035_height_1k.png").string();

        albedoPaths[12] = gl3::resolveAssetPath("textures/sand/ground_0024_color_1k.jpg").string();
        normalPaths[12] = gl3::resolveAssetPath("textures/sand/ground_0024_normal_opengl_1k.png").string();
        roughPaths[12]  = gl3::resolveAssetPath("textures/sand/ground_0024_roughness_1k.jpg").string();
        aoPaths[12] = gl3::resolveAssetPath("textures/sand/ground_0024_ao_1k.jpg").string();;
        heightPaths[12] = gl3::resolveAssetPath("textures/sand/ground_0024_height_1k.png").string();

        albedoPaths[13] = gl3::resolveAssetPath("textures/rock_0001_color_1k.jpg").string();
        normalPaths[13] = gl3::resolveAssetPath("textures/rock_0001_normal_opengl_1k.png").string();
        roughPaths[13]  = gl3::resolveAssetPath("textures/rock_0001_roughness_1k.jpg").string();
        //aoPaths[13] = gl3::resolveAssetPath("textures/rock_0001_ao_1k.jpg").string();;
        heightPaths[13] = gl3::resolveAssetPath("textures/rock_0001_height_1k.png").string();

        albedoPaths[14] = gl3::resolveAssetPath("textures/metal/metal_0081_color_1k_edited.jpg").string();
        normalPaths[14] = gl3::resolveAssetPath("textures/metal/metal_0081_normal_opengl_1k.png").string();
        roughPaths[14]  = gl3::resolveAssetPath("textures/metal/metal_0081_roughness_1k.jpg").string();
        aoPaths[14] = gl3::resolveAssetPath("textures/metal/metal_0081_ao_1k.jpg").string();;
        heightPaths[14] = gl3::resolveAssetPath("textures/metal/metal_0081_height_1k.png").string();

        //albedoPaths[4] = gl3::resolveAssetPath("textures/cobble.jpg").string();

        albedoPaths[15] = gl3::resolveAssetPath("textures/water/water.png").string();
        normalPaths[15] = gl3::resolveAssetPath("textures/ice/others_0002_normal_opengl_1k.png").string();
        roughPaths[15]  = gl3::resolveAssetPath("textures/ice/others_0002_roughness_1k.jpg").string();
        aoPaths[15] = gl3::resolveAssetPath("textures/ice/others_0002_ao_1k.jpg").string();;
        heightPaths[15] = gl3::resolveAssetPath("textures/ice/others_0002_height_1k.png").string();

        albedoPaths[16] = gl3::resolveAssetPath("textures/crystal/ground_0025_color_1k_edited.jpg").string();
        normalPaths[16] = gl3::resolveAssetPath("textures/crystal/ground_0025_normal_opengl_1k.png").string();
        aoPaths[16] = gl3::resolveAssetPath("textures/crystal/ground_0025_ao_1k.jpg").string();;
        roughPaths[16]  = gl3::resolveAssetPath("textures/crystal/ground_0025_roughness_1k.jpg").string();
        heightPaths[16] = gl3::resolveAssetPath("textures/crystal/ground_0025_height_1k.png").string();

        //albedoPaths[6] = gl3::resolveAssetPath("textures/water.png").string();

        albedoPaths[17] = gl3::resolveAssetPath("textures/blood/blood.png").string();
        normalPaths[17] = gl3::resolveAssetPath("textures/flesh/flesh_normal_opengl_1k.png").string();
        roughPaths[17]  = gl3::resolveAssetPath("textures/flesh/flesh_roughness_1k.jpg").string();
        aoPaths[17] = gl3::resolveAssetPath("textures/flesh/flesh_ao_1k.jpg").string();;
        heightPaths[17] = gl3::resolveAssetPath("textures/flesh/flesh_height_1k.png").string();

        albedoPaths[18] = gl3::resolveAssetPath("textures/EyeMaterial_new.png").string();

        albedoPaths[19] = gl3::resolveAssetPath("textures/lava.jpg").string();
        normalPaths[19] = gl3::resolveAssetPath("textures/lava_NormalGL.jpg").string();
        roughPaths[19] = gl3::resolveAssetPath("textures/lava_Roughness.jpg").string();
        heightPaths[19] = gl3::resolveAssetPath("textures/lava_Displacement.jpg").string();

        materials.beginAsyncTextureLoading(
                albedoPaths, normalPaths, roughPaths, aoPaths, heightPaths
        );

        materialAlbedoArrayTexId = materials.albedoArrayTex;
        materialNormalArrayTexId = materials.normalArrayTex;
        materialRoughArrayTexId  = materials.roughArrayTex;
        materialAOArrayTexId     = materials.aoArrayTex;
        materialHeightArrayTexId = materials.heightArrayTex;

        // Your existing scalar params unchanged
        materials.params[0].roughness = 1.0f; materials.params[0].specular = 0.05f; materials.params[0].uvScale = 0.05f;

        materials.params[1].roughness = 1.0f;
        materials.params[1].specular  = 0.05f;
        materials.params[1].uvScale   = 0.05f;

        materials.params[2].roughness = 1.0f;
        materials.params[2].specular  = 0.05f;
        materials.params[2].uvScale   = 0.02f;

        materials.params[3].roughness = 1.0f;
        materials.params[3].specular  = 0.05f;
        materials.params[3].uvScale   = 0.01f;

        materials.params[4].roughness = 0.3f;
        materials.params[4].specular  = 0.5f;
        materials.params[4].uvScale   = 0.015f;

        materials.params[5].roughness = 0.0f;
        materials.params[5].specular  = 1.0f;
        materials.params[5].uvScale   = 0.015f;

        materials.params[6].roughness = 0.1f;
        materials.params[6].specular  = 0.75f;
        materials.params[6].uvScale   = 0.015f;

        materials.params[7].roughness = 0.95f;
        materials.params[7].specular  = 0.05f;
        materials.params[7].uvScale   = 0.125f;

        materials.params[8].roughness = 0.05f;
        materials.params[8].specular  = 0.9f;
        materials.params[8].uvScale   = 3.9f;

        materials.params[9].roughness = 0.85f;
        materials.params[9].specular  = 0.2f;
        materials.params[9].uvScale   = 0.125f;

        materials.params[10].roughness = 1.0f;
        materials.params[10].specular = 0.05f;
        materials.params[10].uvScale = 0.05f;

        materials.params[11].roughness = 1.0f;
        materials.params[11].specular  = 0.05f;
        materials.params[11].uvScale   = 0.05f;

        materials.params[12].roughness = 1.0f;
        materials.params[12].specular  = 0.05f;
        materials.params[12].uvScale   = 0.02f;

        materials.params[13].roughness = 1.0f;
        materials.params[13].specular  = 0.05f;
        materials.params[13].uvScale   = 0.01f;

        materials.params[14].roughness = 0.3f;
        materials.params[14].specular  = 0.5f;
        materials.params[14].uvScale   = 0.015f;

        materials.params[15].roughness = 0.0f;
        materials.params[15].specular  = 1.0f;
        materials.params[15].uvScale   = 0.015f;

        materials.params[16].roughness = 0.1f;
        materials.params[16].specular  = 0.75f;
        materials.params[16].uvScale   = 0.015f;

        materials.params[17].roughness = 0.0f;
        materials.params[17].specular  = 0.2f;
        materials.params[17].uvScale   = 0.0125f;

        materials.params[18].roughness = 0.05f;
        materials.params[18].specular  = 0.9f;
        materials.params[18].uvScale   = 3.9f;

        materials.params[19].roughness = 0.85f;
        materials.params[19].specular  = 0.2f;
        materials.params[19].uvScale   = 0.125f;

        for (int i = 0; i < M; ++i) {
            rough[i]   = materials.params[i].roughness;
            spec[i]    = materials.params[i].specular;
            uvScale[i] = materials.params[i].uvScale;
        }
    }

    void Game::setupSpellContext()
    {
        skillTree.Reset();
        SpellWorldContext ctx;
        ctx.chunks = chunkManager.get();
        ctx.physics = voxelPhysics.get();
        ctx.skillTree = &skillTree;
        ctx.worldToChunk = [](float w){ return worldToChunk(w); };
        ctx.getCameraFront = [this](){ return getCameraFront(); };
        ctx.getPlayerPosition = [this]() {
            return characterController->getPosition();
        };
        ctx.getEnemyPosition = [this](uint64_t id, glm::vec3& position) {
            if (!enemyManager || !voxelPhysics) return false;

            const auto* enemy = enemyManager->findByBodyId(id);
            auto* body = voxelPhysics->getBodyById(id);

            if (!enemy ||
                !body ||
                enemy->inst.pendingRemoval ||
                enemy->inst.hp <= 0.0f) {
                return false;
            }

            position = body->position;
            return true;
        };
        ctx.getChunkMin = [this](const ChunkCoord& c){ return getChunkMin(c); };
        ctx.markChunkModified = [this](const ChunkCoord& c){ markChunkModified(c); };
        ctx.sampleNormalAtWorld = [this](const glm::vec3& p){ return sampleNormalAtWorld(p); };
        ctx.sampleDensityAtWorld = [this](const glm::vec3& p){ return sampleDensityAtWorld(p); };
        const uint64_t myEpoch = mainDispatcher.epoch();
        ctx.mainThreadDispatcher = [this, myEpoch](std::function<void()> task) {
            mainDispatcher.dispatch([this, myEpoch, task = std::move(task)]() mutable {
                if (mainDispatcher.epoch() != myEpoch) return;
                task();
            });
        };
        spellSystem = std::make_shared<SpellSystem>(ctx);
    };

    void Game::setupControls() {
        characterController = std::make_unique<CharacterController>(
                chunkManager.get(),
                voxelPhysics.get(),
                5.8f,
                2.5f
        );

        //player-body collision callback
        characterController->setPlayerBodyCollisionCallback(
                [this](gl3::VoxelPhysicsBody* body,
                       const glm::vec3& hitPos,
                       const glm::vec3& hitNormal,
                       float playerSpeed) {
                    onPlayerBodyCollision(body, hitPos, hitNormal, playerSpeed);
                }
        );

    }

    void Game::setupPhysics() {
        voxelPhysics = std::make_unique<VoxelPhysicsManager>(chunkManager.get());
        // body-body collision callback
        voxelPhysics->setBodyBodyCollisionCallback(
                [this](gl3::VoxelPhysicsBody* bodyA,
                       gl3::VoxelPhysicsBody* bodyB,
                       const glm::vec3& hitPos,
                       const glm::vec3& hitNormal,
                       float impactSpeed,
                       float normalImpactSpeed) {
                    onBodyBodyCollision(
                            bodyA,
                            bodyB,
                            hitPos,
                            hitNormal,
                            impactSpeed,
                            normalImpactSpeed
                    );
                }
        );
        // body-world collision callback
        voxelPhysics->setVoxelCollisionCallback(
                [this](gl3::VoxelPhysicsBody* body, const glm::vec3& hitPos,
                       const glm::vec3& hitNormal, float impactSpeed)
                {
                    // Enemies slamming into a thin edge or point get cut
                    if (body && enemyManager &&
                        -glm::dot(body->velocity, hitNormal) > 6.0f * VOXEL_SIZE) {
                        for (auto& enemy : enemyManager->all()) {
                            if (enemy.inst.bodyId != body->id) continue;
                            const float sharpness = glm::clamp(
                                    (0.3f - voxelPhysics->solidFractionAround(hitPos, 1.5f * VOXEL_SIZE)) / 0.3f,
                                    0.0f, 1.0f);
                            if (sharpness > 0.0f) {
                                enemyManager->applyDamageSphere(body->id, hitPos, 0.5f * VOXEL_SIZE, 0.0f,
                                                                sharpness * 150.0f); // tuning value
                            }
                            break;
                        }
                    }
                    onSpellCollision(body, hitPos, hitNormal, impactSpeed);
                }
        );

        //BodyBodyPreCollision Callback
        voxelPhysics->setBodyBodyPreSolveCallback(
                [this](gl3::VoxelPhysicsBody* bodyA,
                       gl3::VoxelPhysicsBody* bodyB,
                       const glm::vec3& hitPos,
                       const glm::vec3& hitNormal,
                       float impactSpeed) -> bool
                {
                    CollisionDecision dA = decideCollisionResponse(*bodyA, bodyB, hitPos, hitNormal, impactSpeed);
                    CollisionDecision dB = decideCollisionResponse(*bodyB, bodyA, hitPos, -hitNormal, impactSpeed);

                    // apply stick immediately (pre-solve, before bounce)
                    if (dA.stick) {
                        bodyA->stuck = true;
                        bodyA->stuckToBodyId = bodyB->id;
                        bodyA->velocity = glm::vec3(0.0f);
                        bodyA->angularVelocity = glm::vec3(0.0f);
                        bodyA->stuckOffset = bodyA->position - bodyB->position;
                    }
                    if (dB.stick) {
                        bodyB->stuck = true;
                        bodyB->stuckToBodyId = bodyA->id;
                        bodyB->velocity = glm::vec3(0.0f);
                        bodyB->angularVelocity = glm::vec3(0.0f);
                        bodyB->stuckOffset = bodyB->position - bodyA->position;
                    }

                    // If either side says no physics resolve, skip bounce
                    if (dA.ignoreCollision || dB.ignoreCollision || !dA.resolvePhysics || !dB.resolvePhysics) {
                        return false;
                    }

                    return true;
                }
        );

        voxelPhysics->setBodyStepCallback(
                [this](gl3::VoxelPhysicsBody* body, const glm::vec3& from, const glm::vec3& to)
                {
                    if (!body) return;
                    if (enemyManager) enemyManager->onWormStep(body, from, to);
                    if (body->ownerSpell &&
                        body->ownerSpell->formationParams.type == FormationType::SPEAR &&
                        body->useAxisProbes && !body->shattered) {
                        const glm::vec3 tipOffset = body->probeAxis * (body->probeLength * 0.5f);
                        const glm::vec3 fromTip = body->pierceStarted ? from + tipOffset : from;
                        const glm::vec3 toTip = to + tipOffset;
                        body->pierceStarted = true;

                        const float stepLength = glm::length(toTip - fromTip);
                        if (stepLength <= 1e-6f) return;
                        const glm::vec3 dir = (toTip - fromTip) / stepLength;

                        // Material of the densest solid corner around p. Air is stored as material 0
                        // (= stone), so a nearest-voxel lookup would charge the spear for flying.
                        const auto solidMaterial = [this](const glm::vec3& p) {
                            const glm::vec3 base = glm::floor(p / VOXEL_SIZE) * VOXEL_SIZE;
                            glm::vec3 best = p;
                            float bestDensity = -1.0e9f;
                            for (int i = 0; i < 8; ++i) {
                                const glm::vec3 c = base + glm::vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1) * VOXEL_SIZE;
                                const float d = sampleDensityAtWorld(c);
                                if (d > bestDensity) { bestDensity = d; best = c; }
                            }
                            return sampleMaterialAtWorld(chunkManager.get(), best);
                        };

                        // Walk the tip path, paying hardness * distance for solid ground
                        const int samples = std::max(1, static_cast<int>(std::ceil(stepLength / (0.25f * VOXEL_SIZE))));
                        const float ds = stepLength / static_cast<float>(samples);
                        float travelled = 0.0f;
                        bool broke = false;
                        for (int i = 1; i <= samples && !broke; ++i) {
                            const glm::vec3 p = fromTip + dir * (ds * static_cast<float>(i));
                            if (sampleDensityAtWorld(p) >= 0.0f) {
                                const uint32_t ground = solidMaterial(p);
                                // A piercing spear "collides" each time the tip enters ground
                                if (body->payload &&
                                    (!body->tipInSolid || (body->payload->trigger == SpellTrigger::Material &&
                                                           ground == body->payload->material))) {
                                    if (!body->tipInSolid) ++body->contactCount;
                                    body->contactPending = true;
                                    body->contactPoint = p;
                                    body->contactNormal = -dir;
                                    body->contactVelocity = body->velocity;
                                    body->contactMaterial = ground;
                                }
                                body->tipInSolid = true;
                                const auto pen = evaluatePenetration(
                                        static_cast<uint32_t>(body->material), ground,
                                        ds, body->penetrationEnergy,
                                        body->ownerSpell->formationParams.hardnessBonus);
                                body->penetrationEnergy = pen.remainingEnergy;
                                broke = pen.status != PenetrationStatus::Passed;
                                travelled += pen.distance;
                            } else {
                                body->tipInSolid = false;
                                travelled += ds;
                            }
                        }

                        // Cut the tunnel in pieces the carver accepts
                        const float cutRadius = glm::clamp(body->probeRadius * 0.8f,
                                                           1.1f * VOXEL_SIZE, 4.0f * VOXEL_SIZE);
                        const float piece = 0.5f * CHUNK_SIZE * VOXEL_SIZE;
                        for (float done = 0.0f; done < travelled; done += piece) {
                            try {
                                const auto cut = VoxelCarver::carveSweptCapsule(
                                        chunkManager.get(), fromTip + dir * done,
                                        fromTip + dir * std::min(done + piece, travelled), cutRadius,
                                        static_cast<uint32_t>(body->material),
                                        body->ownerSpell->formationParams.hardnessBonus);
                                if (cut.status == VoxelCarver::SweptCarveStatus::Success) {
                                    for (const auto& c : cut.carve.modifiedChunks) markChunkModified(c);
                                } else if (cut.status == VoxelCarver::SweptCarveStatus::HardnessBlocked) {
                                    broke = true;
                                    break;
                                }
                            } catch (const std::exception&) {
                                break; // outside the chunk grid
                            }
                        }

                        if (broke) {
                            body->shattered = true;
                            const glm::vec3 tint = body->ownerSpell->formationColor;
                            spawnImpactEffect(fromTip + dir * travelled, -dir,
                                              glm::length(body->velocity) / 400.0f, 100, tint);
                        }
                    }
                    if (body->material != 9) return;
                    switch(sampleMaterialAtWorld(chunkManager.get(),body->position+(glm::normalize(body->velocity)*body->radius)))
                    {
                        case 2u:
                            if (body->material == 9u)
                                convertSolidWorldToMaterial(body->position, body->radius * 2.5f, 6u);
                            body->velocity*=-0.95;
                            break;
                        case 4u:
                            if (body->material == 9u&& sampleTypeAtWorld(chunkManager.get(),body->position)==1u)
                                convertSolidWorldToType(body->position, body->radius * 1.5f, 3u);
                            break;
                        case 5u:
                               //else if(body->material == 9u)
                              //  convertSolidWorldToType(body->position, body->radius * 1.0f, 0u);
                            convertSolidWorldToType(body->position, body->radius * 2.25f, 3u);
                            break;
                        case 6u:
                        case 7u:
                        case 9u:
                            if (body->material == 9u&& sampleTypeAtWorld(chunkManager.get(),body->position)==1u)
                                convertSolidWorldToType(body->position, body->radius * 1.5f, 3u);
                            break;
                        default:
                            const float burnRadius = glm::max(body->radius * 1.5f, VOXEL_SIZE);
                            applyMaterial9BurnAlongSegment(from, to, burnRadius);
                    }
                }
        );

        enemyManager = std::make_unique<EnemyManager>();
        enemyManager->init(voxelPhysics.get(),chunkManager.get(), this);
        enemyManager->setEnemyDamageCallback(
                [this](gl3::VoxelPhysicsBody* body,
                       float damage) {
                    onEnemyDamage(body, damage);
                }
        );
        waveManager.init(enemyManager.get());
    }

    bool Game::initAudio() {
        if (!g_SoundManager.init()) {
            return false;
        }

        // Load all sounds using SoundIDs
        g_SoundManager.loadMusic(SoundID::MainMenuTheme,
                                 resolveAssetPath("audio/charlvera-eclipse-of-the-cosmos-241713.mp3").string());
        g_SoundManager.loadMusic(SoundID::BackgroundMusic,
                                 resolveAssetPath("audio/charlvera-dancing-among-comets-241708.mp3").string());
        g_SoundManager.loadMusic(SoundID::BossTheme,
                                 resolveAssetPath("audio/charlvera-galactic-sonata-241706.mp3").string());

        g_SoundManager.loadSound(SoundID::Collision,
                                 resolveAssetPath("audio/lordsonny-small-rock-break-194553.mp3").string());
        g_SoundManager.loadSound(SoundID::CollisionBreak,
                                 resolveAssetPath("audio/lordsonny-punch-a-rock-161647.mp3").string());
        g_SoundManager.loadSound(SoundID::Fire,
                                 resolveAssetPath("audio/alice_soundz-fire-sound-effects-224089.mp3").string());
        g_SoundManager.loadSound(SoundID::WaterSplash,
                                 resolveAssetPath("audio/universfield-water-splash-199583.mp3").string());
        g_SoundManager.loadSound(SoundID::Suffocate,
                                 resolveAssetPath("audio/kuzu420-running-out-of-oxygen-suffocation-sfx-485955.mp3").string());

        g_SoundManager.loadSound(SoundID::Jump,
                                 resolveAssetPath("audio/dragon-studio-whoosh-cinematic-376875.mp3").string());
        g_SoundManager.loadSound(SoundID::Run,
                                 resolveAssetPath("audio/blendertimer-person-running-loop-245173_2.mp3").string());
        g_SoundManager.loadSound(SoundID::Step,
                                 resolveAssetPath("audio/blendertimer-person-walking-on-gravel-loop-528372_2.mp3").string());
        g_SoundManager.loadSound(SoundID::Velocity,
                                 resolveAssetPath("audio/dragon-studio-whoosh-cinematic-376875_VelocityVersion.mp3").string());
        g_SoundManager.loadSound(SoundID::Land,
                                 resolveAssetPath("audio/universfield-character-fall-impact-352287.mp3").string());
        g_SoundManager.loadSound(SoundID::MeatStick,
                                 resolveAssetPath("audio/universfield-slime-impact-352473.mp3").string());
        g_SoundManager.loadSound(SoundID::Crunch,
                                 resolveAssetPath("audio/saboteurcomics-superfast-crunch-405118.mp3").string());
        g_SoundManager.loadSound(SoundID::PlayerDamage,
                                 resolveAssetPath("audio/dragon-studio-punch-431475.mp3").string());

        g_SoundManager.loadSound(SoundID::ButtonClick,
                                 resolveAssetPath("audio/creatorshome-digital-click-357350_2.mp3").string());
        g_SoundManager.loadSound(SoundID::ButtonHover,
                                 resolveAssetPath("audio/lesiakower-minimalist-button-hover-sound-effect-399749.mp3").string());
        g_SoundManager.loadSound(SoundID::MenuClose,
                                 resolveAssetPath("audio/litupsubway-ui-close-sfx-513359.mp3").string());

        // Set initial volumes
        g_SoundManager.setMusicVolume(0.8f);
        g_SoundManager.setSFXVolume(1.0f);

        return true;
    }

    void Game::updateGameplayFrame() {
        updateDeltaTime();

        const float targetFovSpeed = characterController
                                     ? glm::length(characterController->getVelocity())
                                     : 0.0f;

        const float blend = 1.0f - std::exp(-deltaTime / 0.4f);
        smoothedFovSpeed += (targetFovSpeed - smoothedFovSpeed) * blend;

        spellSystem->update(deltaTime);

        glfwPollEvents();
        update();
        if (enemyManager) {
           enemyManager->update(deltaTime, cameraPos /* player pos */);
        }

        //std::cout<<waveManager.isWaveActive()<<" wave active!\n";
        if (!waveManager.isWaveActive() && !sandboxMode&& !tutorialMode) {
            bool hasLivingEnemies = false;
            waveManager.update(deltaTime, cameraPos);
        }

        if (!waveManager.isWaveActive()) {
            bool hasLivingEnemies = false;
            for (auto& e : enemyManager->all()) {
                if (e.inst.hp > 0.0f && !e.inst.pendingRemoval) {
                    hasLivingEnemies = true;
                    break;
                }
            }

            if (!hasLivingEnemies&&waveManager.getRemainingBudget()<=0) {
                waveManager.startNextWave();
            }
        }

        updatePhysics();
        if (tutorialMode) {
            updateTutorial();
        }
        updateImpactEffects(deltaTime);

        updateChunkBurns(deltaTime);

        {
            TRACY_CPU_ZONE("Game::Dispatcher");
            mainDispatcher.execute();
        }
    }

    void Game::renderGameplayFrame()
    {
        // 1) main scene - render to postFBO
        glBindFramebuffer(GL_FRAMEBUFFER, postFBO);
        glViewport(0, 0, windowWidth, windowHeight);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        if (!DebugMode1) renderSkybox();
        renderChunks();
        renderAnimatedVoxels();
        renderPhysicsFormations();
        renderImpactEffects();
        renderEnemies();
        renderSpellPreview();
        renderSpellHeatTrails();

        // Trigger blasts and spell anchors
        {
            const float aspect = windowHeight == 0 ? (float)windowWidth
                                                   : (float)windowWidth / (float)windowHeight;
            const float fov = 45.0f * (1.0f + smoothedFovSpeed /
                              (characterController->settings.terminalVelocity / 4.0f)) * settings.fov;
            const glm::mat4 viewProj =
                    glm::perspective(glm::radians(fov), aspect, nearPlane, farPlane) *
                    glm::lookAt(cameraPos, cameraPos + getCameraFront(), getCameraUp());

            std::vector<SpellVfx::Anchor> anchors;
            if (voxelPhysics) {
                for (const auto& body : voxelPhysics->getBodies()) {
                    if (body && body->isAnchor && body->payload) {
                        anchors.push_back({body->position, spellEffectColor(body->payload->reaction),
                                           body->radius});
                    }
                }
            }
            spellVfx.render(viewProj, cameraPos, (float)glfwGetTime(), anchors);
        }

            // 2) fluid pass - render to fluidFBO
            glBindFramebuffer(GL_FRAMEBUFFER, fluidFBO);
            glViewport(0, 0, windowWidth, windowHeight);
            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
            glClearColor(0, 0, 0, 0);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            renderFluids();

            // 3) final composite - render to compositeFBO
            glBindFramebuffer(GL_FRAMEBUFFER, compositeFBO);
            glViewport(0, 0, windowWidth, windowHeight);
            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_FALSE);
            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);

            postShader->use();

            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, postColorTex);
            postShader->setInt("uSceneColor", 0);

            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, postDepthTex);
            postShader->setInt("uSceneDepth", 1);

            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_2D, fluidColorTex);
            postShader->setInt("uFluidColor", 2);

            glActiveTexture(GL_TEXTURE3);
            glBindTexture(GL_TEXTURE_2D, fluidDepthTex);
            postShader->setInt("uFluidDepth", 3);

            glActiveTexture(GL_TEXTURE4);
            glBindTexture(GL_TEXTURE_2D, fluidThicknessTex);
            postShader->setInt("uFluidThickness", 4);

            postShader->setFloat("uNear", 0.1f);
            postShader->setFloat("uFar", 500.0f);

            bool inside = isPointInsideFluid(cameraPos);
            postShader->setInt("uCameraInsideFluid", inside ? 1 : 0);
            glm::vec3 currentFluidTint = sampleFluidColorAtWorld(cameraPos);
            postShader->setVec3("uFluidFogColor", currentFluidTint);
            postShader->setFloat("uFluidFogDensity", 0.1f);

            glBindVertexArray(postVAO);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glBindVertexArray(0);

        {
            TRACY_CPU_ZONE("Game::GameplayFrame:PostProcessing");

            // 4) Post-processing chain (ping-pong)

            GLuint currentTexture = compositeColorTex;
            int ping = 0;


            if (renderSpeedLines(currentTexture, postProcessFBO[ping])) {
                currentTexture = postProcessColor[ping];
                ping ^= 1;
            }


            if (renderDamageFeedback(currentTexture, postProcessFBO[ping])) {
                currentTexture = postProcessColor[ping];
                ping ^= 1;
            }

            // 5) Render final result to screen

            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glViewport(0, 0, windowWidth, windowHeight);

            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_FALSE);

            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);

            renderTextureToScreen(currentTexture);

            const float aspect = (windowHeight == 0)
                                 ? static_cast<float>(windowWidth)
                                 : static_cast<float>(windowWidth) / static_cast<float>(windowHeight);

            const glm::mat4 projection = glm::perspective(
                    glm::radians(
                            (45.0f * (1.0f + smoothedFovSpeed / (characterController->settings.terminalVelocity / 4.0f)))
                            * settings.fov
                    ),
                    aspect,
                    nearPlane,
                    farPlane
            );

            const glm::mat4 view = glm::lookAt(
                    cameraPos,
                    cameraPos + getCameraFront(),
                    getCameraUp()
            );


            renderWorldBorder(projection * view, characterController->getPosition());

            renderGameplayUI();

            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
        }
    }

    void gl3::Game::beginGameplayPreload(bool newRun)
    {
        if (worldGeneration.valid()) {
            worldGeneration.wait();
            if (preloadMeshFence) {
                glDeleteSync(preloadMeshFence);
                preloadMeshFence = nullptr;
            }

            preloadMeshChunks.clear();
            preloadMeshIndex = 0;

            try {
                worldGeneration.get();
            } catch (const std::exception& e) {
                std::cerr << "Previous world generation failed: " << e.what() << '\n';
            } catch (...) {
                std::cerr << "Previous world generation failed with an unknown error\n";
            }
        }

        doNewRun = newRun;

        mainDispatcher.bumpEpochAndClear();

        gameplayInitialized = false;
        preloadStage = PreloadStage::NotStarted;
        preloadStageName = "Starting...";
    }

    float gl3::Game::tickGameplayPreload()
    {
        if (gameplayInitialized) {
            preloadStageName = "Ready";
            return 1.0f;
        }

        if (preloadStage == PreloadStage::NotStarted) {
            if (!bootLoaded) {
                preloadStage = PreloadStage::Boot_Skybox;
            } else if (doNewRun) {
                preloadStage = PreloadStage::Run_Physics;
                setPlayerHealth(getPlayerMaxHealth());
            } else {
                preloadStage = PreloadStage::Done;
            }
        }


        switch (preloadStage)
        {
            // ---------------- immutable boot ----------------
            case PreloadStage::Boot_Skybox:
                preloadStageName = "Preparing skybox...";
                setupSkybox();
                preloadStage = PreloadStage::Boot_Nebula;
                return 0.10f;

            case PreloadStage::Boot_Nebula:
                preloadStageName = "Baking nebula cubemap...";
                bakeNebulaCubemap(512);
                preloadStage = PreloadStage::Boot_PostProcessor;
                return 0.20f;

            case PreloadStage::Boot_PostProcessor:
                preloadStageName = "Preparing Post-processing...";
                initPostFBO();
                initFluidFBO();
                initCompositeFBO();
                initPostProcessBuffers();
                preloadStage = PreloadStage::Boot_SSBOs;
                return 0.25f;

            case PreloadStage::Boot_SSBOs:
                preloadStageName = "Setting up GPU buffers...";
                //setupSSBOsAndTables();
                //MAX_CHUNKS_GPU = (int)chunkManager->maxChunksGpu();
                //setupChunkBatchBuffers(MAX_CHUNKS_GPU);
                preloadStage = PreloadStage::Boot_Materials;
                return 0.30f;

            case PreloadStage::Boot_Materials:
                preloadStageName = "Loading materials...";

                try {
                    fillMaterialTable();
                    initMaterialRules();
                    preloadStage = PreloadStage::Boot_MaterialsWaiting;
                } catch (const std::exception& e) {
                    std::cerr << "Material loading failed: " << e.what() << '\n';
                    preloadStageName = "Material loading failed; check the log.";
                    preloadStage = PreloadStage::Boot_MaterialsFailed;
                }

                return 0.30f;

            case PreloadStage::Boot_MaterialsWaiting:
                try {
                    if (materials.tickAsyncTextureLoading()) {
                        preloadStage = PreloadStage::Boot_Assets;
                        return 0.40f;
                    }
                } catch (const std::exception& e) {
                    std::cerr << "Material loading failed: " << e.what() << '\n';
                    preloadStageName = "Material loading failed; check the log.";
                    preloadStage = PreloadStage::Boot_MaterialsFailed;
                }

                return 0.30f;

            case PreloadStage::Boot_MaterialsFailed:
                return 0.30f;

            case PreloadStage::Boot_Assets:
                preloadStageName = "Loading assets...";
                initSphereMeshCache();
                ensurePreviewCube();
                ensurePreviewSphereMesh();
                ensurePreviewCylinder();
                preloadStage = PreloadStage::Boot_VEffects;
                return 0.50f;

            case PreloadStage::Boot_VEffects:
                preloadStageName = "Finalizing effects...";
                setupVEffects();
                createImpactNoiseTexture();
                initImpactInstancing();
                bootLoaded = true;

                preloadStage = doNewRun ? PreloadStage::Run_Physics : PreloadStage::Done;
                return 0.60f;

                // ---------------- mutable run ----------------
            case PreloadStage::Run_Physics:
                preloadStageName = "Setting up physics...";
                clearWorldAndGameplayObjects();
                setupPhysics();
                preloadStage = PreloadStage::Run_SpellSystem;
                return 0.65f;

            case PreloadStage::Run_SpellSystem:
                preloadStageName = "Setting up magic System...";
                if (spellSystem) {
                    spellSystem->clear();
                    spellSystem.reset();
                }
                setupSpellContext();
                preloadStage = PreloadStage::Run_Controls;
                return 0.70f;

            case PreloadStage::Run_Controls:
                preloadStageName = "Setting up controls...";
                setupControls();
                preloadStage = PreloadStage::Run_Input;
                return 0.75f;

            case PreloadStage::Run_Input:
                preloadStageName = "Setting up input...";
                setupInput();
                waveManager.resetWaveState();
                preloadStage = PreloadStage::Run_World;
                return 0.80f;

            case PreloadStage::Run_World:
                preloadStageName = "Generating world...";

                try {
                    chunkRenderer->clearLightCaches();
                    chunkManager->clearAll();

                    worldGeneration = std::async(
                            std::launch::async,
                            [this]() {
                                return generateChunks();
                            }
                    );

                    preloadStage = PreloadStage::Run_WorldWaiting;
                } catch (const std::exception& e) {
                    std::cerr << "Could not start world generation: " << e.what() << '\n';
                    preloadStageName = "World generation failed; check the log.";
                    preloadStage = PreloadStage::Run_WorldFailed;
                }

                return 0.80f;

            case PreloadStage::Run_WorldWaiting:
                if (worldGeneration.wait_for(std::chrono::seconds(0)) !=
                    std::future_status::ready) {
                    return 0.80f;
                }

                try {
                    cameraPos = worldGeneration.get();
                    characterController->setPosition(cameraPos);
                    preloadStage = PreloadStage::Run_Camera;
                    return 0.88f;
                } catch (const std::exception& e) {
                    std::cerr << "World generation failed: " << e.what() << '\n';
                } catch (...) {
                    std::cerr << "World generation failed with an unknown error\n";
                }

                preloadStageName = "World generation failed; check the log.";
                preloadStage = PreloadStage::Run_WorldFailed;
                return 0.80f;

            case PreloadStage::Run_WorldFailed:
                return 0.80f;

            case PreloadStage::Run_Camera:
                preloadStageName = "Setting up camera...";
                setupCamera();
                assert(DIM == gl3::CHUNK_SIZE + 2 && "DIM must be CHUNK_SIZE+2 for padded uploadVoxelChunk");
                preloadStage = PreloadStage::Run_Lighting;
                return 0.92f;

            case PreloadStage::Run_Lighting:
            {
                preloadStageName = "Preparing lighting...";

                emissiveBillboards.clear();

                chunkRenderer->updateLightSpatialHash();
                chunkRenderer->uploadMergedLightsToGPU();
                chunkRenderer->collectMergedEmissiveBillboards(emissiveBillboards);

                preloadMeshChunks.clear();
                preloadMeshIndex = 0;

                constexpr int radius = 2;

                const int playerCX = worldToChunk(cameraPos.x);
                const int playerCY = worldToChunk(cameraPos.y);
                const int playerCZ = worldToChunk(cameraPos.z);

                chunkManager->forEachChunk([&](Chunk* chunk) {
                    if (!chunk || chunk->isCleared || !chunk->voxelData) {
                        return;
                    }

                    const ChunkCoord& c = chunk->coord;

                    if (std::abs(c.x - playerCX) <= radius &&
                        std::abs(c.y - playerCY) <= radius &&
                        std::abs(c.z - playerCZ) <= radius) {
                        preloadMeshChunks.push_back(c);
                    }
                });

                const float chunkSize = CHUNK_SIZE * VOXEL_SIZE;

                auto distanceSquared = [&](const ChunkCoord& c) {
                    const glm::vec3 center =
                            (glm::vec3(c.x, c.y, c.z) + glm::vec3(0.5f)) * chunkSize;

                    const glm::vec3 offset = center - cameraPos;
                    return glm::dot(offset, offset);
                };

                std::sort(
                        preloadMeshChunks.begin(),
                        preloadMeshChunks.end(),
                        [&](const ChunkCoord& a, const ChunkCoord& b) {
                            return distanceSquared(a) < distanceSquared(b);
                        }
                );

                preloadStage = PreloadStage::Run_SpawnMeshes;
                return 0.92f;
            }

            case PreloadStage::Run_SpawnMeshes:
            {
                preloadStageName = "Preparing nearby terrain...";

                try {
                    if (preloadMeshIndex < preloadMeshChunks.size()) {
                        const ChunkCoord coord = preloadMeshChunks[preloadMeshIndex];
                        Chunk* chunk = chunkManager->getChunk(coord);

                        if (!chunk || chunk->isCleared || !chunk->voxelData) {
                            ++preloadMeshIndex;
                            return 0.94f;
                        }

                        if (chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT) {
                            if (chunkManager->allocateGpuSlot(coord, cameraPos) ==
                                FixedGridChunkManager::INVALID_GPU_SLOT) {
                                throw std::runtime_error(
                                        "No GPU slot available for spawn terrain"
                                );
                            }
                        }

                        const glm::vec3 center =
                                chunkManager->getChunkMin(coord) +
                                glm::vec3(CHUNK_SIZE * VOXEL_SIZE * 0.5f);

                        const float distance = glm::distance(center, cameraPos);

                        int lod = 0;
                        if (distance > lodDistance3) lod = 3;
                        else if (distance > lodDistance2) lod = 2;
                        else if (distance > lodDistance1) lod = 1;

                        if (!chunkRenderer->tryRebuildChunkMeshes(chunk, lod)) {
                            return 0.94f;
                        }

                        chunk->terrainFade = 1.0f;
                        ++preloadMeshIndex;
                        return 0.94f;
                    }

                    chunkManager->purgeStaleDirtyChunks([&](const ChunkCoord& coord) {
                        Chunk* chunk = chunkManager->getChunk(coord);
                        return !chunk || chunk->meshDirty || !chunk->gpuCache.isValid;
                    });

                    chunkRenderer->buildAndUploadChunkLightIndexBuffer(
                            worldToChunk(cameraPos.x),
                            worldToChunk(cameraPos.y),
                            worldToChunk(cameraPos.z),
                            RenderingRange
                    );

                    preloadMeshFence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);

                    if (!preloadMeshFence) {
                        throw std::runtime_error("Could not create spawn terrain fence");
                    }

                    glFlush();
                    preloadStage = PreloadStage::Run_SpawnMeshesWaiting;
                    return 0.98f;
                } catch (const std::exception& e) {
                    std::cerr << "Spawn terrain preparation failed: " << e.what() << '\n';
                    preloadStageName = "Terrain preparation failed; check the log.";
                    preloadStage = PreloadStage::Run_WorldFailed;
                    return 0.94f;
                }
            }

            case PreloadStage::Run_SpawnMeshesWaiting:
            {
                const GLenum result = glClientWaitSync(preloadMeshFence, 0, 0);

                if (result == GL_TIMEOUT_EXPIRED) {
                    return 0.98f;
                }

                glDeleteSync(preloadMeshFence);
                preloadMeshFence = nullptr;

                if (result == GL_WAIT_FAILED) {
                    std::cerr << "Spawn terrain GPU fence failed\n";
                    preloadStageName = "Terrain preparation failed; check the log.";
                    preloadStage = PreloadStage::Run_WorldFailed;
                    return 0.94f;
                }

                preloadStage = PreloadStage::Done;
                return 0.99f;
            }

            case PreloadStage::Done:
            default:
                gameplayInitialized = true;
                needsNewRun = false;
                preloadStageName = "Ready";
                return 1.0f;
        }
    }

    void Game::clearWorldAndGameplayObjects()
    {
        animatedVoxelIndexMap.clear();
        nextAnimatedVoxelID = 1;

        chunkManager->clearAll();
    }

    void Game::setPaused(bool p)
    {
        if (paused == p) return;

        paused = p;
        deltaTime = 0.0f;
        lastFrameTime = static_cast<float>(glfwGetTime());
        hasPreviousMousePos = false;

        if (paused) {
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        } else {
            pauseSubmenu = PauseSubmenu::Main;
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        }
    }

    void Game::togglePaused()
    {
        setPaused(!paused);
    }

    void Game::renderGameplayUI()
    {
        // HUD + pause menu overlay
        imguiLayer.beginFrame();

        if (!paused) {
            if (tutorialMode) {
                renderTutorialPanel();
            } else if (sandboxMode) {
                renderSandboxPanel();
            }
        }

        {
            static float displayedFps = 0.0f;
            static double nextUpdate = 0.0;

            const ImGuiIO& io = ImGui::GetIO();
            const double now = ImGui::GetTime();

            if (now >= nextUpdate && io.Framerate > 0.0f) {
                displayedFps = io.Framerate;
                nextUpdate = now + 0.25;
            }

            ImGui::SetNextWindowPos(
                    ImVec2(io.DisplaySize.x - 12.0f, 12.0f),
                    ImGuiCond_Always,
                    ImVec2(1.0f, 0.0f)
            );
            ImGui::SetNextWindowBgAlpha(0.35f);

            const ImGuiWindowFlags flags =
                    ImGuiWindowFlags_NoDecoration |
                    ImGuiWindowFlags_AlwaysAutoResize |
                    ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoFocusOnAppearing |
                    ImGuiWindowFlags_NoNav |
                    ImGuiWindowFlags_NoInputs;

            if (ImGui::Begin("HUD_FPS", nullptr, flags)) {
                ImGui::Text("%.0f FPS", displayedFps);
            }
            ImGui::End();
        }

        // ----------------
        // Spell bar (bottom centre)
        // ----------------
        if (!paused) {
            keyBindings.cancelCapture();
            const ImGuiIO& io = ImGui::GetIO();
            const float size = 112.0f, gap = 12.0f;
            const float left = (io.DisplaySize.x - (3.0f * size + 2.0f * gap)) * 0.5f;
            const char* slotIds[] = {"CastSlot1", "CastSlot2", "CastSlot3"};
            const char* shapeNames[] = {"Sphere", "Wall", "Platform", "Cube", "Cylinder", "Hollow sphere", "Spear"};
            const char* triggerNames[] = {"", "Timer", "Collision", "Material"};
            const char* effectNames[] = {"", "Burst", "Explosion", "Convert", "Expand", "Cast"};

            for (std::size_t slot = 0; slot < spellcraftLoadout.size() && slot < 3; ++slot) {
                const SpellDefinition& definition = spellcraftLoadout[slot];
                // fixed direction, so the icon does not turn with the camera
                const auto resolved = resolveSpellDefinition(
                        definition, glm::vec3(0.0f), glm::vec3(0, 0, -1), glm::vec3(0, 1, 0));

                std::string combo;
                if (definition.trigger != SpellTrigger::None && definition.reaction != SpellReaction::None) {
                    combo = std::string(triggerNames[static_cast<int>(definition.trigger)]) + " > " +
                            effectNames[static_cast<int>(definition.reaction)];
                }
                const glm::vec3 c = combo.empty() ? glm::vec3(0.55f, 0.8f, 1.0f)
                                                  : spellEffectColor(definition.reaction);
                drawSpellHudSlot(
                        ImGui::GetBackgroundDrawList(),
                        ImVec2(left + slot * (size + gap), io.DisplaySize.y - size - 16.0f), size,
                        spellFormations(resolved), keyBindings.keyName(slotIds[slot]),
                        shapeNames[static_cast<int>(definition.shape)], combo,
                        ImGui::ColorConvertFloat4ToU32(ImVec4(c.r, c.g, c.b, 1.0f)),
                        keyBindings[slotIds[slot]].isHeld);
            }
        }

        // ----------------
        // (A) Health bar
        // ----------------
        {
            ImGuiWindowFlags flags =
                    ImGuiWindowFlags_NoDecoration |
                    ImGuiWindowFlags_AlwaysAutoResize |
                    ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoFocusOnAppearing |
                    ImGuiWindowFlags_NoNav;

            const ImVec2 pad(12.0f, 12.0f);
            ImGui::SetNextWindowPos(pad, ImGuiCond_Always);

            ImGui::SetNextWindowBgAlpha(0.35f);

            if (ImGui::Begin("HUD_Health", nullptr, flags))
            {
                float maxH = glm::max(1.0f, playerMaxHealth);
                float frac = glm::clamp(playerHealth / maxH, 0.0f, 1.0f);

                ImGui::TextUnformatted("Health");
                ImGui::SetWindowFontScale(2);
                ImGui::PushItemWidth(320.0f);

                ImVec4 col = ImVec4(1.0f - frac, frac, 0.15f, 1.0f);
                ImGui::PushStyleColor(ImGuiCol_PlotHistogram, col);
                ImGui::ProgressBar(frac, ImVec2(320.0f, 30.0f));
                ImGui::PopStyleColor();

                ImGui::Text("%d / %d", (int)playerHealth, (int)playerMaxHealth);
                ImGui::PopItemWidth();
            }

            renderWaveModeUI();

            // In ImGui rendering:
            float intensity = waveManager.getWaveIntensity();
            ImVec4 textColor = ImVec4(1.0f, 1.0f - intensity, 1.0f - intensity, 1.0f);

            ImGui::PushStyleColor(ImGuiCol_Text, textColor);
            ImGui::Text("Wave: %d", waveManager.getCurrentWave());
         //   ImGui::Text("Enemies: %d", waveManager.getEnemiesRemaining());
            ImGui::PopStyleColor();

            if (waveManager.isBossActive()) {
                float bossHP = waveManager.getBossHealthPercent();
                ImGui::ProgressBar(bossHP, ImVec2(-1, 0), "BOSS");
            };

            ImGui::PushStyleColor(ImGuiCol_Text, textColor);
           //ImGui::Text("Enemies spawned: %d", waveManager.getSpawnedEnemies());
            //ImGui::Text("Enemies alive : %d", enemyManager->getEnemiesAlive());
           /* for (int i = 0; i < enemyManager->getEnemiesAlive(); ++i) {
                glm::vec3 diff = (enemyManager->getEnemyPos(i)-cameraPos);
                float dist = glm::sqrt(diff.x*diff.x+diff.y*diff.y+diff.z*diff.z);
              //  ImGui::Text("Enemy: %d", i+1);
                ImGui::Text("distance : %f", dist);
                //ImGui::Text("Mesh valid : %d", enemyManager->getEnemyRenderingMesh(i));
                ImGui::Text("HP : %f", enemyManager->getEnemyHP(i));
                //ImGui::Text("Material : %f", enemyManager->getEnemyMat(i));

            }*/
            ImGui::PopStyleColor();

            ImGui::End();
        }

        // ----------------
        // (B) Pause menu
        // ----------------
        if (paused&&waveManager.getCurrentWaveMode()!=WaveMode::UpgradeSelection)
        {
            ImGuiIO& io = ImGui::GetIO();
            const ImVec2 center(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f);

            ImGui::SetNextWindowPos(center, ImGuiCond_Always, ImVec2(0.5f, 0.5f));
            if (pauseSubmenu == PauseSubmenu::Spellcraft) {
                ImGui::SetNextWindowSize(
                        ImVec2(
                                std::min(1000.0f, io.DisplaySize.x * 0.96f),
                                std::min(800.0f, io.DisplaySize.y * 0.96f)
                        ),
                        ImGuiCond_Always
                );
            } else {
                ImGui::SetNextWindowSize(ImVec2(520, 420), ImGuiCond_Always);
            }

            ImGuiWindowFlags flags =
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoCollapse |
                    ImGuiWindowFlags_NoTitleBar;

            ImGui::SetNextWindowBgAlpha(0.80f);

            if (ImGui::Begin("PauseMenu", nullptr, flags))
            {
                const ImVec2 btnSize(520.0f * 0.75f, 42.0f);
                ImGui::SetNextWindowSize(ImVec2(520, 480), ImGuiCond_Always);

                const auto menuButton = [&](const char* label, SoundID sound = SoundID::ButtonClick) {
                    ImGui::Spacing();
                    ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);
                    const bool clicked = ImGui::Button(label, btnSize);
                    if (clicked) {
                        g_SoundManager.playSound(sound, 1.0f, 1.0f, true, true, 4);
                    }
                    if (ImGui::IsItemHovered() && lastHoveredButton != label) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = label;
                    }
                    return clicked;
                };

                const auto menuTitle = [](const char* title) {
                    ImGui::SetWindowFontScale(1.8f);
                    ImGui::SetCursorPosX((520.0f - ImGui::CalcTextSize(title).x) * 0.5f);
                    ImGui::TextUnformatted(title);
                    ImGui::SetWindowFontScale(1.0f);
                    ImGui::Separator();
                    ImGui::Spacing();
                };

                if (pauseSubmenu == PauseSubmenu::Main)
                {
                    ImGui::SetWindowFontScale(1.8f);
                    ImGui::SetCursorPosY(14.0f);
                    ImGui::SetCursorPosX((520.0f - ImGui::CalcTextSize("Paused").x) * 0.5f);
                    ImGui::TextUnformatted("Paused");
                    ImGui::SetWindowFontScale(1.0f);

                    ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();

                    ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);
                    if (ImGui::Button("Resume", btnSize))
                    {
                        g_SoundManager.playSound(SoundID::MenuClose, 1.0f, 1.0f);
                        setPaused(false);
                    }
                    const char* resumeBtnId = "menu_resume";
                    if (ImGui::IsItemHovered() && lastHoveredButton != resumeBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = resumeBtnId;
                    }

                    ImGui::Spacing();
                    ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);
                    if (ImGui::Button("Settings", btnSize))
                    {
                        g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true,4);
                        pauseSubmenu = PauseSubmenu::Settings;
                    }
                    const char* settingsBtnId = "menu_settings";
                    if (ImGui::IsItemHovered() && lastHoveredButton != settingsBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = settingsBtnId;
                    }

                    ImGui::Spacing();
                    ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);
                    if (ImGui::Button("Skill Tree", btnSize))
                    {
                        g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true,4);
                        pauseSubmenu = PauseSubmenu::SkillTree;
                    }
                    const char* skillTreeBtnId = "menu_skills";
                    if (ImGui::IsItemHovered() && lastHoveredButton != settingsBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = settingsBtnId;
                    }

                    ImGui::Spacing();
                    ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);

                    if (ImGui::Button("Spellcraft", btnSize)) {
                        g_SoundManager.playSound(
                                SoundID::ButtonClick, 1.0f, 1.0f, true, true, 4
                        );
                        pauseSubmenu = PauseSubmenu::Spellcraft;
                    }

                    if (tutorialMode) {
                        if (menuButton("Tutorial Options")) pauseSubmenu = PauseSubmenu::TutorialOptions;
                    } else if (sandboxMode) {
                        if (menuButton("Sandbox Options")) pauseSubmenu = PauseSubmenu::SandboxOptions;
                    } else {
                        if (menuButton("Cheats")) pauseSubmenu = PauseSubmenu::Cheats;
                    }

                    ImGui::Spacing();
                    ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);
                    if (ImGui::Button("Back to Main Menu", btnSize)) {
                        sandboxMode = false;
                        tutorialMode = false;
                        g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true,4);
                        setPaused(false);
                        requestSceneChange(SceneId::MainMenu);
                        SoLoud::handle musicHandle = g_SoundManager.playMusic(SoundID::MainMenuTheme, true, 1.0f);
                    }
                    const char* mainMenuBtnId = "menu_mainMenu";
                    if (ImGui::IsItemHovered() && lastHoveredButton != mainMenuBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = mainMenuBtnId;
                    }

                    ImGui::Spacing();
                    ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);
                    if (ImGui::Button("Exit to Desktop", btnSize)) {
                        g_SoundManager.playSound(SoundID::MenuClose, 1.0f, 1.0f);
                        glfwSetWindowShouldClose(getWindow(), true);
                    }
                    const char* escapeBtnId = "menu_escape";
                    if (ImGui::IsItemHovered() && lastHoveredButton != escapeBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = escapeBtnId;
                    }
                }
                else if(pauseSubmenu == PauseSubmenu::SkillTree)
                {
                    skillTree.Draw();
                }
                else if (pauseSubmenu == PauseSubmenu::Spellcraft)
                {
                    ImGui::SetWindowFontScale(1.35f);

                    ImGui::TextUnformatted("SPELLCRAFT");
                    ImGui::TextWrapped("Configure your three spells.");
                    ImGui::TextDisabled(
                            "Visual prototype: choices and stats do not affect gameplay yet."
                    );
                    ImGui::Separator();

                    const float footerHeight =
                            ImGui::GetFrameHeightWithSpacing() + ImGui::GetStyle().ItemSpacing.y;

                    pauseSpellcraftUI.draw(
                            getSpellcraftLoadout(),
                            std::max(
                                    260.0f,
                                    ImGui::GetContentRegionAvail().y - footerHeight
                            )
                    );

                    if (ImGui::Button("Back", ImVec2(140.0f, 0.0f))) {
                        g_SoundManager.playSound(SoundID::MenuClose, 1.0f, 1.0f);
                        pauseSubmenu = PauseSubmenu::Main;
                    }

                    ImGui::SetWindowFontScale(1.0f);
                }
                else if (pauseSubmenu == PauseSubmenu::SandboxOptions)
                {
                    menuTitle("Sandbox Options");

                    ImGui::TextDisabled("Spawn enemy");
                    const float spawnWidth = (btnSize.x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
                    int column = 0;
                    for (const auto& type : waveManager.availableEnemyTypes()) {
                        if (column == 0) {
                            ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);
                        } else {
                            ImGui::SameLine();
                        }
                        if (ImGui::Button(type.name, ImVec2(spawnWidth, 34.0f))) {
                            g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true, 4);
                            spawnSandboxEnemy(type);
                        }
                        column = 1 - column;
                    }

                    ImGui::Spacing();
                    ImGui::Separator();

                    if (menuButton("Clear Enemies") && enemyManager) {
                        std::vector<uint64_t> ids;
                        for (const auto& e : enemyManager->all()) {
                            if (e.inst.hp > 0.0f && !e.inst.pendingRemoval) {
                                ids.push_back(e.inst.bodyId);
                            }
                        }
                        for (uint64_t id : ids) {
                            enemyManager->destroyEnemy(id);
                        }
                    }
                    if (menuButton("Reset Stage")) {
                        setPaused(false);
                        requestSceneChange(SceneId::Loading);
                    }
                    if (menuButton("Back", SoundID::MenuClose)) pauseSubmenu = PauseSubmenu::Main;
                }
                else if (pauseSubmenu == PauseSubmenu::TutorialOptions)
                {
                    menuTitle("Tutorial Options");

                    if (menuButton("Restart Tutorial")) {
                        setTutorialMode(true);
                        setPaused(false);
                        requestSceneChange(SceneId::Loading);
                    }
                    if (tutorial.stage() == Tutorial::Stage::Enemies && menuButton("Respawn Enemies")) {
                        spawnTutorialEnemies();
                    }
                    if (menuButton(tutorial.stage() == Tutorial::Stage::Done ? "Finish Tutorial" : "Skip Tutorial")) {
                        tutorialMode = false;
                        setPaused(false);
                        requestSceneChange(SceneId::MainMenu);
                        g_SoundManager.playMusic(SoundID::MainMenuTheme, true, 1.0f);
                    }
                    if (menuButton("Back", SoundID::MenuClose)) pauseSubmenu = PauseSubmenu::Main;
                }
                else if (pauseSubmenu == PauseSubmenu::Cheats)
                {
                    menuTitle("Cheats");

                    ImGui::TextDisabled("Player Mode");
                    const char* modes[] = {"Normal", "God Mode", "Ghost Mode", "Reduced Damage"};
                    for (int i = 0; i < IM_ARRAYSIZE(modes); ++i) {
                        ImGui::SetCursorPosX((520.0f - btnSize.x) * 0.5f);
                        if (ImGui::RadioButton(modes[i], currentPlayerMode == i)) {
                            currentPlayerMode = static_cast<PlayerMode>(i);
                        }
                    }

                    ImGui::Spacing();
                    ImGui::Separator();

                    ImGui::TextDisabled("Actions");
                    menuButton("Unlock All");
                    menuButton("Skip Wave");

                    ImGui::Spacing();
                    ImGui::Separator();
                    if (menuButton("Back", SoundID::MenuClose)) pauseSubmenu = PauseSubmenu::Main;
                }
                else // Settings submenu
                {
                    ImGui::SetWindowFontScale(1.4f);
                    ImGui::TextUnformatted("Settings");
                    ImGui::SetWindowFontScale(1.0f);
                    ImGui::Separator();

                    bool changed = false;

                    changed |= ImGui::SliderFloat("Mouse Sensitivity", &settings.sensitivity, 0.01f, 1.0f, "%.3f");
                    const char* sensitivityBtnId = "settings_sensitivity";
                    if (ImGui::IsItemHovered() && lastHoveredButton != sensitivityBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = sensitivityBtnId;
                    }

                    changed |= ImGui::SliderFloat("Master Volume", &settings.masterVolume, 0.0f, 1.0f, "%.2f");
                    const char* masterBtnId = "settings_master";
                    if (ImGui::IsItemHovered() && lastHoveredButton != masterBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = masterBtnId;
                    }

                    changed |= ImGui::SliderFloat("SFX Volume", &settings.sfxVolume, 0.0f, 1.0f, "%.2f");
                    const char* sfxBtnId = "settings_sfx";
                    if (ImGui::IsItemHovered() && lastHoveredButton != sfxBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = sfxBtnId;
                    }

                    changed |= ImGui::SliderFloat("Music Volume", &settings.musicVolume, 0.0f, 1.0f, "%.2f");
                    const char* musicBtnId = "settings_music";
                    if (ImGui::IsItemHovered() && lastHoveredButton != musicBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = musicBtnId;
                    }

                    changed |= ImGui::SliderFloat("Gamma", &settings.gamma, 0.5f, 2.5f, "%.2f");
                    const char* gammaBtnId = "settings_gamma";
                    if (ImGui::IsItemHovered() && lastHoveredButton != gammaBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = gammaBtnId;
                    }

                    changed |= ImGui::SliderFloat("Brightness", &settings.brightness, 0.1f, 2.0f, "%.2f");
                    const char* brightnessBtnId = "settings_brightness";
                    if (ImGui::IsItemHovered() && lastHoveredButton != brightnessBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = brightnessBtnId;
                    }

                    changed |= ImGui::SliderFloat("Field of View", &settings.fov, 0.5f, 1.5f, "%.2f");
                    const char* fovBtnId = "settings_fov";
                    if (ImGui::IsItemHovered() && lastHoveredButton != fovBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = fovBtnId;
                    }

                    const char* modeLabels[] = {"Fullscreen", "Windowed", "Borderless"};
                    int mode = static_cast<int>(settings.displayMode);
                    if (ImGui::Combo("Display Mode", &mode, modeLabels, IM_ARRAYSIZE(modeLabels))) {
                        g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true,4);
                        settings.displayMode = static_cast<DisplayMode>(mode);
                        changed = true;
                    }
                    const char* displayModeBtnId = "settings_displayMode";
                    if (ImGui::IsItemHovered() && lastHoveredButton != displayModeBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = displayModeBtnId;
                    }

                    std::vector<const char*> resLabels;
                    resLabels.reserve(commonResolutions.size());
                    for (auto& r : commonResolutions) resLabels.push_back(r.label);

                    if (ImGui::Combo("Resolution", &settings.resolutionIndex, resLabels.data(), (int)resLabels.size())) {
                        g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true,4);
                        changed = true;
                    }
                    const char* pickResolutionBtnId = "settings_pickResolution";
                    if (ImGui::IsItemHovered() && lastHoveredButton != pickResolutionBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = pickResolutionBtnId;
                    }
                    if (ImGui::Button("Set native display resolution.", ImVec2(180, 38))) {
                        g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true,4);
                        pickResolutionFromNativeMonitor(false);
                    }
                    const char* setNativeBtnId = "settings_setNative";
                    if (ImGui::IsItemHovered() && lastHoveredButton != setNativeBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = setNativeBtnId;
                    }

                    ImGui::Spacing();
                    if (changed) {
                        g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true,4);
                        applyAudioSettings();
                    }

                    ImGui::Spacing();
                    if (ImGui::Button("Apply Display", ImVec2(180, 38))) {
                        g_SoundManager.playSound(SoundID::ButtonClick, 1.0f, 1.0f, true, true,4);
                        applyDisplaySettings();
                    }
                    const char* applyBtnId = "settings_apply";
                    if (ImGui::IsItemHovered() && lastHoveredButton != applyBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = applyBtnId;
                    }
                    ImGui::SameLine();
                    if (ImGui::CollapsingHeader("Controls")) {
                        ImGui::TextDisabled("Click a key, then press the new one. Esc cancels.");
                        ImGui::BeginChild("##controls", ImVec2(0.0f, 220.0f), true);
                        const auto& list = keyBindings.bindings();
                        for (int i = 0; i < KeyBindings::kCount; ++i) {
                            ImGui::PushID(i);
                            ImGui::TextUnformatted(list[i].label);
                            ImGui::SameLine(220.0f);
                            const std::string key = keyBindings.capturing() == i
                                                    ? "Press a key..."
                                                    : KeyBindings::name(list[i].primary);
                            if (ImGui::Button(key.c_str(), ImVec2(160.0f, 0.0f))) keyBindings.startCapture(i);
                            ImGui::PopID();
                        }
                        ImGui::EndChild();
                        if (ImGui::Button("Reset keys", ImVec2(140.0f, 0.0f))) keyBindings.resetAndSave();
                    }

                    if (ImGui::Button("Back", ImVec2(140, 38))) {
                        g_SoundManager.playSound(SoundID::MenuClose, 1.0f, 1.0f);
                        pauseSubmenu = PauseSubmenu::Main;
                    }
                    const char* backBtnId = "settings_back";
                    if (ImGui::IsItemHovered() && lastHoveredButton != backBtnId) {
                        g_SoundManager.playSound(SoundID::ButtonHover, 1.0f, 1.0f, true, true, 4);
                        lastHoveredButton = backBtnId;
                    }
                }

                ImGui::End();
            }
        }

        imguiLayer.endFrame();
    }

    void Game::renderWaveModeUI()
    {
        switch (waveManager.getCurrentWaveMode())
        {
            case WaveMode::Preperation:
                renderPreparationUI();
                break;

            case WaveMode::Hunt:
                renderHuntUI();
                break;

            case WaveMode::Survival:
                renderSurvivalUI();
                break;

            case WaveMode::Mining:
                renderMiningUI();
                break;

            case WaveMode::Defense:
                renderDefenseUI();
                break;

            case WaveMode::Destruction:
                renderDestructionUI();
                break;

            case WaveMode::Infection:
                renderInfectionUI();
                break;

            case WaveMode::UpgradeSelection:
                renderUpgradeSelectionUI();
                break;
        }
    }

    void Game::renderCenteredTopText(const std::string& text)
    {
        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 20.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );

        if (ImGui::Begin("HUD_CenterText", nullptr, flags))
        {
            ImGui::SetWindowFontScale(5.0f);
            ImGui::TextUnformatted(text.c_str());
            ImGui::SetWindowFontScale(1.0f);
        }

        ImGui::End();
    }

    void Game::renderPreparationUI()
    {
        renderCenteredTopText(
                "Next up: " +
                std::string(waveManager.getNextWaveModeString())
        );

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 100.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );
        if (ImGui::Begin("HUD_Description", nullptr, flags))
        {
            ImGui::SetWindowFontScale(3.0f);
            ImGui::TextUnformatted(waveManager.getNextWaveModeDescription());
            ImGui::SetWindowFontScale(1.0f);
        }
        ImGui::End();

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 180.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );
        if (ImGui::Begin("HUD_Timer", nullptr, flags))
        {
            renderProgressBar(
                    "Time remaining",
                    1-waveManager.getRemainingTimerPercent(),
                    nullptr
            );
        }
        ImGui::End();
    }

    void Game::renderHuntUI()
    {
        renderCenteredTopText("Hunt");

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 100.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );

        if (ImGui::Begin("HUD_Hunt", nullptr, flags))
        {
            ImGui::SetWindowFontScale(3.0f);

            ImGui::Text(
                    "Enemies remaining: %d",
                    waveManager.getEnemiesRemaining()
            );
            ImGui::SetWindowFontScale(1.0f);

        }

        ImGui::End();
    }

    void Game::renderProgressBar(
            const char* label,
            float progress,
            const char* overlay)
    {
        ImGui::SetWindowFontScale(3.0f);
        ImGui::TextUnformatted(label);
        ImGui::SetWindowFontScale(1.0f);

        ImGui::ProgressBar(
                glm::clamp(progress, 0.0f, 1.0f),
                ImVec2(400.0f, 30.0f),
                overlay
        );
    }

    void Game::renderSurvivalUI()
    {
        renderCenteredTopText("Survival");

        float progress = 1.0f-waveManager.getRemainingTimerPercent();

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 100.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );

        if (ImGui::Begin("HUD_Survival", nullptr, flags))
        {
            renderProgressBar(
                    "Time remaining",
                    progress,
                    nullptr
            );
        }

        ImGui::End();
    }

    void Game::renderMiningUI()
    {
        renderCenteredTopText(
                std::string("Mining material: ") +
                materialToString(waveManager.materialToMine, 1)
        );

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 100.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );

        if (ImGui::Begin("HUD_Mining", nullptr, flags))
        {
            float progress = ((float)waveManager.materialMined/(float)waveManager.materialNeeded);

            ImGui::ProgressBar(
                    progress,
                    ImVec2(400.0f, 30.0f)
            );

            ImGui::SameLine();

            ImGui::Text(
                    "%d%%",
                    static_cast<int>(progress * 100.0f)
            );
        }

        ImGui::End();
    }

    void Game::renderDefenseUI()
    {
        renderCenteredTopText("Defense");

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 100.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );

        if (ImGui::Begin("HUD_Defense", nullptr, flags))
        {
            //float hp = waveManager.getDefenseHealthPercent();
            float hp = 70.0f;
            float time = 1.0f-waveManager.getRemainingTimerPercent();

            ImGui::TextUnformatted("Base Health");

            ImGui::ProgressBar(
                    hp,
                    ImVec2(400.0f, 30.0f),
                    "HP"
            );

            ImGui::Spacing();

            ImGui::TextUnformatted("Time Remaining");

            ImGui::ProgressBar(
                    time,
                    ImVec2(400.0f, 30.0f)
            );
        }

        ImGui::End();
    }

    void Game::renderDestructionUI()
    {
        renderCenteredTopText("Destruction");

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 100.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );

        if (ImGui::Begin("HUD_Defense", nullptr, flags))
        {
            //float hp = waveManager.getDefenseHealthPercent();
            float hp = 70.0f;
            float time = 1.0f-waveManager.getRemainingTimerPercent();

            ImGui::TextUnformatted("Base Health");

            ImGui::ProgressBar(
                    hp,
                    ImVec2(400.0f, 30.0f),
                    "HP"
            );

            ImGui::Spacing();

            ImGui::TextUnformatted("Time Remaining");

            ImGui::ProgressBar(
                    time,
                    ImVec2(400.0f, 30.0f)
            );
        }

        ImGui::End();
    }

    void Game::renderInfectionUI()
    {
        renderCenteredTopText("Infection");

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(displaySize.x * 0.5f, 100.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.0f)
        );

        if (ImGui::Begin("HUD_Infection", nullptr, flags))
        {
            //float progress = waveManager.getInfectionProgress();
            float progress = 0.7f;


            ImVec4 color(
                    1.0f,
                    1.0f - progress,
                    1.0f - progress,
                    1.0f
            );

            ImGui::PushStyleColor(
                    ImGuiCol_PlotHistogram,
                    color
            );

            ImGui::TextUnformatted("Infection Progress:");

            ImGui::ProgressBar(
                    progress,
                    ImVec2(400.0f, 30.0f),
                    nullptr
            );

            ImGui::PopStyleColor();

            ImGui::TextUnformatted("Time Remaining:");
            float time = 1.0f-waveManager.getRemainingTimerPercent();

            ImGui::ProgressBar(
                    time,
                    ImVec2(400.0f, 30.0f)
            );
        }

        ImGui::End();
    }

    void Game::renderUpgradeSelectionUI()
    {
        setPaused(true);

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;

        ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoBackground;

        ImGui::SetNextWindowPos(
                ImVec2(
                        displaySize.x * 0.5f,
                        displaySize.y * 0.5f
                ),
                ImGuiCond_Always,
                ImVec2(0.5f, 0.5f)
        );

        if (ImGui::Begin("HUD_UpgradeSelection", nullptr, flags))
        {
            ImGui::SetWindowFontScale(2.0f);

            const ImVec2 buttonSize(250.0f, 150.0f);

            if (ImGui::Button("Heal 25% Health", buttonSize))
            {
                // Select upgrade A
                setPlayerHealth(glm::clamp(getPlayerHealth()+getPlayerMaxHealth()*0.25f, getPlayerHealth(), getPlayerMaxHealth()));
                waveManager.setCompletion(true);
                setPaused(false);
            }

            ImGui::SameLine();

            if (ImGui::Button("Gain Max Health", buttonSize))
            {
                // Select upgrade B
                setPlayerMaxHealth(getPlayerMaxHealth()*2);
                waveManager.setCompletion(true);
                togglePaused();
                setPaused(false);

            }

            ImGui::SameLine();

            const char* skillPageNames[] =
                    {
                            "Fire",
                            "Water",
                            "Lightning",
                            "Crystal",
                            "Stone",
                            "Blood"
                    };

            ImGui::BeginGroup();

            const float comboWidth = buttonSize.x;
            const float comboHeight = 35.0f;

            ImGui::SetNextItemWidth(comboWidth);

            if (ImGui::BeginCombo(
                    "##SkillPage",
                    skillPageNames[selectedSkillPage]))
            {
                for (int i = 0; i < 6; ++i)
                {
                    bool selected = selectedSkillPage == i;

                    if (ImGui::Selectable(
                            skillPageNames[i],
                            selected))
                    {
                        selectedSkillPage = i;
                    }

                    if (selected)
                        ImGui::SetItemDefaultFocus();
                }

                ImGui::EndCombo();
            }

            ImGui::SetCursorPosY(
                    ImGui::GetCursorPosY() - ImGui::GetStyle().ItemSpacing.y
            );

            if (ImGui::Button(
                    "Gain a Level",
                    ImVec2(buttonSize.x, buttonSize.y - comboHeight)))
            {
                skillTree.GiveLevel(selectedSkillPage);

                waveManager.setCompletion(true);
                togglePaused();
                setPaused(false);
            }

            ImGui::EndGroup();
        }

        ImGui::End();
    }

    void Game::initPostFBO()
    {
        // Cleanup if re-init (e.g. resize)
        if (postFBO) {
            glDeleteFramebuffers(1, &postFBO);
            glDeleteTextures(1, &postColorTex);
            glDeleteTextures(1, &postDepthTex);
            postFBO = postColorTex = postDepthTex = 0;
        }

        glGenFramebuffers(1, &postFBO);
        glBindFramebuffer(GL_FRAMEBUFFER, postFBO);

        // Color: HDR-ish so glow has headroom
        glGenTextures(1, &postColorTex);
        glBindTexture(GL_TEXTURE_2D, postColorTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, windowWidth, windowHeight, 0, GL_RGBA, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, postColorTex, 0);

        // Depth: MUST be a texture to sample in post
        glGenTextures(1, &postDepthTex);
        glBindTexture(GL_TEXTURE_2D, postDepthTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, windowWidth, windowHeight, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, postDepthTex, 0);

        GLenum drawBufs[] = { GL_COLOR_ATTACHMENT0 };
        glDrawBuffers(1, drawBufs);

        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            std::cerr << "postFBO incomplete!\n";
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        // Fullscreen tri + shader
        if (!postVAO) CreateFullscreenTriangle(postVAO, postVBO);

        // Load your post shader (paths should match resolveAssetPath usage)
        postShader = std::make_unique<Shader>("shaders/post_fullscreen.vert", "shaders/post_fog_glow.frag");
    }

    void Game::initPostProcessBuffers()
    {
        // cleanup
        glDeleteFramebuffers(2, postProcessFBO);
        glDeleteTextures(2, postProcessColor);

        glGenFramebuffers(2, postProcessFBO);
        glGenTextures(2, postProcessColor);

        for (int i = 0; i < 2; i++)
        {
            glBindFramebuffer(GL_FRAMEBUFFER, postProcessFBO[i]);

            glBindTexture(GL_TEXTURE_2D, postProcessColor[i]);

            glTexImage2D(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA16F,
                    windowWidth,
                    windowHeight,
                    0,
                    GL_RGBA,
                    GL_FLOAT,
                    nullptr);

            glTexParameteri(GL_TEXTURE_2D,
                            GL_TEXTURE_MIN_FILTER,
                            GL_LINEAR);

            glTexParameteri(GL_TEXTURE_2D,
                            GL_TEXTURE_MAG_FILTER,
                            GL_LINEAR);

            glFramebufferTexture2D(
                    GL_FRAMEBUFFER,
                    GL_COLOR_ATTACHMENT0,
                    GL_TEXTURE_2D,
                    postProcessColor[i],
                    0);

            GLenum drawBuffers[] =
                    {
                            GL_COLOR_ATTACHMENT0
                    };

            glDrawBuffers(1, drawBuffers);

            if (glCheckFramebufferStatus(GL_FRAMEBUFFER)
                != GL_FRAMEBUFFER_COMPLETE)
            {
                std::cerr
                        << "Post process framebuffer "
                        << i
                        << " incomplete\n";
            }
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    void Game::beginPostProcess(GLuint destinationFBO)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, destinationFBO);

        glViewport(0, 0, windowWidth, windowHeight);

        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);

        glClear(GL_COLOR_BUFFER_BIT);
    }

////-----Run-Method-----------------------------------------------------------------------------------------------------------------------------

    void Game::run() {
        TracyGpuContext
        TRACY_CPU_ZONE("Game::run");

        while (!glfwWindowShouldClose(window)) {
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            glfwPollEvents();

            if (sceneManager.current()) {
                sceneManager.current()->update(*this, deltaTime);
            }

            sceneManager.applyPendingChange();

            if (sceneManager.current()) {
                sceneManager.current()->render(*this);
            }

            glfwSwapBuffers(window);
            TracyGpuCollect;
            FrameMark;
        }
    }


////----Chunk Management Code-------------------------------------------------------------------------------------------------------------------

    bool Game::hasSolidVoxels(const gl3::Chunk &chunk) {
        for (int x = 0; x <= CHUNK_SIZE; ++x)
            for (int y = 0; y <= CHUNK_SIZE; ++y)
                for (int z = 0; z <= CHUNK_SIZE; ++z)
                    if (chunk.voxels(x,y,z).isSolid())
                        return true;
        return false;
    }

    glm::vec3 Game::getChunkMin(const ChunkCoord& coord) const {
        return glm::vec3(coord.x * CHUNK_SIZE * gl3::VOXEL_SIZE,
                         coord.y * CHUNK_SIZE * gl3::VOXEL_SIZE,
                         coord.z * CHUNK_SIZE * gl3::VOXEL_SIZE);
    }

    glm::vec3 Game::getChunkMax(const ChunkCoord& coord) const {
        return glm::vec3((coord.x + 1) * CHUNK_SIZE * gl3::VOXEL_SIZE,
                         (coord.y + 1) * CHUNK_SIZE * gl3::VOXEL_SIZE,
                         (coord.z + 1) * CHUNK_SIZE * gl3::VOXEL_SIZE);
    }



    void Game::markChunkModified(const ChunkCoord &coord) {
        Chunk *chunk = chunkManager->getOrCreateChunk(coord);
        if (chunk) {
            if (!chunk->isCleared&&chunk->voxelData)
            {
                chunk->meshDirty = true;
                chunkManager->markChunkDirty(coord);
            }

            for (int dx=-1; dx<=1; ++dx)
                for (int dy=-1; dy<=1; ++dy)
                    for (int dz=-1; dz<=1; ++dz) {
                        ChunkCoord neighbor{coord.x + dx, coord.y + dy, coord.z + dz};
                        Chunk *neighborChunk = chunkManager->getOrCreateChunk(neighbor);
                        if (neighborChunk) {
                            if (!neighborChunk->isCleared&&neighborChunk->voxelData) {
                                neighborChunk->meshDirty = true;
                                neighborChunk->lightingDirty = true;
                                chunkManager->markChunkDirty(neighborChunk->coord);
                            }
                        }
                    }
        }
    }

    void Game::unloadChunk(const ChunkCoord &coord) {
        Chunk *chunk = chunkManager->getOrCreateChunk(coord);
        if (chunk&&chunk->voxelData) {
            //chunk->clear();
        }
    }

    // Check if chunk is visible (combination of distance and frustum culling)
    bool Game::isChunkVisible(const ChunkCoord& coord) const {
        // Quick distance check first (cheaper)
        const int camCX = worldToChunk(cameraPos.x);
        const int camCY = worldToChunk(cameraPos.y);
        const int camCZ = worldToChunk(cameraPos.z);

        int dx = coord.x - camCX;
        int dy = coord.y - camCY;
        int dz = coord.z - camCZ;

        // Distance culling
        if (dx * dx + dy * dy + dz * dz > RenderingRange * RenderingRange) {
            return false;
        }

        // Frustum culling
        glm::vec3 chunkMin = getChunkMin(coord);
        glm::vec3 chunkMax = getChunkMax(coord);

        return currentFrustum.isAABBVisible(chunkMin, chunkMax);
    }


////----Spell-System-Code-----------------------------------------------------------------------------------------------------------------------

    int Game::estimateAvailableVoxels(const glm::vec3& center, float radius,std::vector<uint32_t> excludedMaterials, uint32_t targetType, int maxNeeded)
    {
        const float radiusSq = radius * radius;

        const int step = 2; //accuracy

        int count = 0;
        auto chunks = chunkManager->getChunksInRadius(center, radius);

        for (const auto& [coord, chunk] : chunks)
        {
            if (!chunk || chunk->isCleared || !chunk->voxelData) {
                continue;
            }

            glm::vec3 chunkMin = getChunkMin(coord);

            int startX = std::max(0, static_cast<int>((center.x - radius - chunkMin.x) / VOXEL_SIZE));
            int endX   = std::min(CHUNK_SIZE, static_cast<int>((center.x + radius - chunkMin.x) / VOXEL_SIZE) + 1);
            int startY = std::max(0, static_cast<int>((center.y - radius - chunkMin.y) / VOXEL_SIZE));
            int endY   = std::min(CHUNK_SIZE, static_cast<int>((center.y + radius - chunkMin.y) / VOXEL_SIZE) + 1);
            int startZ = std::max(0, static_cast<int>((center.z - radius - chunkMin.z) / VOXEL_SIZE));
            int endZ   = std::min(CHUNK_SIZE, static_cast<int>((center.z + radius - chunkMin.z) / VOXEL_SIZE) + 1);

            for (int x = startX; x <= endX; x += step)
                for (int y = startY; y <= endY; y += step)
                    for (int z = startZ; z <= endZ; z += step)
                    {
                        const Voxel& v = chunk->voxels(x,y,z);
                        if (v.type != targetType) continue;
                        bool excluded = false;
                        for(auto& material : excludedMaterials)
                        {
                            if(v.material==material) {
                                excluded = true;
                                break;
                            }
                        }
                        if (excluded) continue;

                        glm::vec3 worldPos = chunkMin + glm::vec3((float)x, (float)y, (float)z) * VOXEL_SIZE;
                        glm::vec3 diff = worldPos - center;
                        if (glm::dot(diff, diff) > radiusSq) continue;

                        ++count;
                        if (count >= maxNeeded) return count;
                    }
        }

        //sampling density adjustments
        if (step == 2) count *= 8;
        else if (step == 3) count *= 27;

        return count;
    }

    void Game::updateChunkBurns(float dt)
    {
        TRACY_CPU_ZONE("Game::updateChunkBurns");

        chunkManager->forEachChunk([&](gl3::Chunk* chunk) {
            if (!chunk) return;
            if (!chunk->burn.active) return;

            chunk->burn.t += dt;
            if (burn01(chunk->burn.t, chunk->burn.duration) >= 1.0f)
            {
                //chunk->clear();
                //chunk->isCleared = true;

                //chunk->gpuCache.vertexCount = 0;

                chunk->meshDirty = false;
                chunk->gpuCache.isValid = true; // "valid but empty"

                chunk->burn.active = false;
            }
        });

        static int tick = 0;
        const bool doPolicyThisFrame = (++tick % 10) == 0;
        if (!doPolicyThisFrame) return;

        chunkManager->forEachChunk([&](gl3::Chunk* chunk) {
            if (!chunk) return;
            if (chunk->isCleared) return;
            if (chunk->burn.active) return;

            if (!chunk->gpuCache.isValid || chunk->gpuCache.vertexCount == 0) return;

            const uint32_t kSmallVtx = 100;

            if (isChunkMeshTooSmall(*chunk, kSmallVtx))
            {
                glm::vec3 chunkMin = getChunkMin(chunk->coord);
                glm::vec3 center   = chunkMin + glm::vec3(CHUNK_SIZE * 0.5f) * VOXEL_SIZE;
                startChunkBurn(chunk, center, (CHUNK_SIZE * 0.6f) * VOXEL_SIZE, /*duration*/ 3.5f);
            }
        });
    }

    bool Game:: isChunkMeshTooSmall(const gl3::Chunk& c, uint32_t vtxThreshold) {
        return c.gpuCache.isValid && c.gpuCache.vertexCount > 0 && c.gpuCache.vertexCount < vtxThreshold;
    }


    void Game::onSpellCollision(gl3::VoxelPhysicsBody* body,
                                const glm::vec3& hitPos,
                                const glm::vec3& hitNormal,
                                float impactSpeed)
    {
        if (!body) return;
        if(body->material==9u || body->fluid)
        {
            return;
        }

        const CollisionDecision decision = decideCollisionResponse(*body, nullptr, hitPos, hitNormal, impactSpeed);
        const auto& rule = materialRules[body->material];

        if (decision.ignoreCollision) return;
        EnemyRuntime* enemy = nullptr;
        for (auto& e : enemyManager->all())
        {
            if (body == e.inst.body)
            {
                enemy = &e;
                break;
            }
        }

        if (enemy && std::strcmp(enemy->inst.type.name, "Consumer") == 0)
        {
            int amount = consumeWorldOfMaterial(body->position, body->radius * 1.5f, 7);
            enemy->inst.hp += amount;
            std::cout << "amount is: " << amount << "\n";
        }

        if (decision.stick&&((body&&enemy&&body!=enemy->inst.body)||!enemy)) {
            body->stuck = true;
            body->angularVelocity = glm::vec3(0.0f);
            body->position = hitPos + hitNormal * body->radius;
            g_SoundManager.playSound(SoundID::MeatStick);
            //body->stuckOffset=glm::normalize(hitPos);
            if (decision.convertWorld) {
                float r = (rule.convertRadius > 0.0f) ? rule.convertRadius*glm::sqrt(body->radius) : (body->radius * 2.5f);
               convertSolidWorldToMaterial(hitPos, r, body->material);
            }
            return;
        }
        if (decision.convertWorld) {
            float r = (rule.convertRadius > 0.0f) ? rule.convertRadius*glm::sqrt(body->radius) : (body->radius * 2.0f);
            std::cout<<"radius? "<<r<<"\n";
            convertSolidWorldToMaterial(hitPos, r, body->material);
        }

        /*if (decision.destroyOther) {
            convertSolidWorldToType(hitPos, (body->radius * 1.5f), 0);
            return;
        }*/

        const float normalSpeed = glm::max(-glm::dot(body->velocity, hitNormal), 0.0f);

        createCraterAtPosition(
                hitPos,
                hitNormal,
                body->mass,
                normalSpeed,
                body->radius
        );
        const float impactPower = calculateImpactPower(body->mass, normalSpeed);

        if(impactSpeed<500.0f)
        {
            SoLoud::handle h = g_SoundManager.playSound3D(
                    SoundID::Collision,
                    hitPos,
                    glm::sqrt(impactSpeed)/100,  // volume
                    1.0f   // pitch
            );

            std::mt19937 rng(std::random_device{}());
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

            uint64_t spellId = (uint64_t)(uintptr_t)body->userData;
            if (auto* spell = spellSystem->findSpellById(spellId)) {
                float mass = spell->physicsBody ? spell->physicsBody->mass : 1.0f;

                float craterStrength = glm::sqrt((impactSpeed * glm::pow(mass,1)*spell->physicsBody->radius)) / 30.0f;
                // Estimate removed voxels from crater strength
                float removedVoxelEstimate = craterStrength * 40.0f;

                /*glm::vec3 tint = spell->formationColor;
                if (glm::length(tint) < 0.001f) {
                    tint = glm::vec3(0.45f, 0.45f, 0.45f);
                }*/
                glm::vec3 tint = glm::vec3(0.45f, 0.45f, 0.45f);
                glm::vec3 variance = glm::vec3(dist(rng));
                tint+=(spell->formationColor/glm::vec3(10));
                tint+=variance;

                spawnImpactEffect(hitPos, hitNormal, impactSpeed, removedVoxelEstimate, tint);
            }
        }
        else
        {
            SoLoud::handle h = g_SoundManager.playSound3D(
                    SoundID::CollisionBreak,
                    hitPos,
                    glm::sqrt(impactSpeed)/100,  // volume
                    1.0f   // pitch
            );

            std::mt19937 rng(std::random_device{}());
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

            uint64_t spellId = (uint64_t)(uintptr_t)body->userData;
            if (auto* spell = spellSystem->findSpellById(spellId)) {
                float mass = spell->physicsBody ? spell->physicsBody->mass : 1.0f;

                float craterStrength = glm::sqrt((impactSpeed * glm::pow(mass,1)*spell->physicsBody->radius)) / 30.0f;
                float spellRadius = glm::max(spell->physicsBody->radius, 0.001f);

                // Estimate removed voxels from crater strength
                float removedVoxelEstimate = craterStrength * 40.0f;

                /*glm::vec3 tint = spell->formationColor;
                if (glm::length(tint) < 0.001f) {
                    tint = glm::vec3(0.45f, 0.45f, 0.45f);
                }*/
                glm::vec3 tint = glm::vec3(0.45f, 0.45f, 0.45f);
                glm::vec3 variance = glm::vec3(dist(rng));
                tint+=(spell->formationColor/glm::vec3(10));
                tint+=variance;

                const float kMinSplitSpeed = 30.0f;
                const size_t kMinSplitVoxels = 15   ;

                if (auto* spell = spellSystem->findSpellById(spellId)) {
                    bool canSplit = impactSpeed > kMinSplitSpeed
                                    && spell->splitCooldown <= 0.0f
                                    && spell->destruct.volume.isInitialized()
                                    && spellSystem->countSolidCorners(spell->destruct.volume) > kMinSplitVoxels;
                    if (canSplit) {
                       /* spellSystem->splitDestructibleObject(spell->destruct, *spell->physicsBody,
                                                             hitPos, hitNormal, 1.0f, glm::sqrt(impactSpeed)/10.0f);*/
                    }
                }
                spawnImpactEffect(hitPos, hitNormal, impactSpeed, removedVoxelEstimate, tint);
            }
        }

    }

    void Game::createCraterAtPosition(const glm::vec3& worldPos,
                                      const glm::vec3& normal,
                                      float mass,
                                      float normalSpeed,
                                      float bodyRadius)
    {
        if (!chunkManager || mass <= 0.0f ||
            bodyRadius <= 0.0f || normalSpeed < 15.0f) {
            return;
        }

        const float intensity = glm::min(
                std::pow(mass / 250.0f, 0.25f) *
                std::pow(normalSpeed / 600.0f, 0.75f),
                3.0f
        );

        const float craterRadius = glm::clamp(
                bodyRadius * (0.35f + 0.7f * intensity),
                1.25f * VOXEL_SIZE,
                24.0f * VOXEL_SIZE
        );

        const float craterDepth = craterRadius *
                                  glm::clamp(0.12f + 0.18f * intensity, 0.12f, 0.65f);

        std::vector<ChunkCoord> touched;

        carveImpact(
                chunkManager.get(),
                worldPos,
                normal,
                craterRadius,
                craterDepth,
                touched
        );

        for (const ChunkCoord& coord : touched) {
            for (int x = -1; x <= 1; ++x) {
                for (int y = -1; y <= 1; ++y) {
                    for (int z = -1; z <= 1; ++z) {
                        const ChunkCoord neighbor{
                                coord.x + x,
                                coord.y + y,
                                coord.z + z
                        };

                        Chunk* chunk = chunkManager->getChunk(neighbor);
                        if (!chunk || chunk->isCleared || !chunk->voxelData) continue;

                        chunk->lightingDirty = true;
                        chunkManager->markChunkDirty(neighbor);
                    }
                }
            }
        }
    }

    void Game::initSphereMeshCache() {
        // Generate sphere meshes at common radii (in voxels)
        const std::vector<float> commonRadii = {
                2.0f * VOXEL_SIZE,
                4.0f * VOXEL_SIZE,
                6.0f * VOXEL_SIZE,
                8.0f * VOXEL_SIZE,
                10.0f * VOXEL_SIZE
        };

        for (float radius : commonRadii) {
            int key = static_cast<int>(radius / VOXEL_SIZE);
            sphereMeshCache[key] = generateIcosphere(radius, 2); // 2 subdivisions
        }

        std::cout << "Initialized " << sphereMeshCache.size() << " sphere meshes\n";
    }

    Game::SphereMesh Game::generateIcosphere(float radius, int subdivisions) {
        SphereMesh mesh;
        mesh.radius = radius;

        // Golden ratio
        const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;

        // 12 vertices of icosahedron
        std::vector<glm::vec3> positions = {
                {-1,  t,  0}, { 1,  t,  0}, {-1, -t,  0}, { 1, -t,  0},
                { 0, -1,  t}, { 0,  1,  t}, { 0, -1, -t}, { 0,  1, -t},
                { t,  0, -1}, { t,  0,  1}, {-t,  0, -1}, {-t,  0,  1}
        };

        // Normalize and scale
        for (auto& p : positions) {
            p = glm::normalize(p) * radius;
        }

        // 20 faces of icosahedron
        std::vector<uint32_t> indices = {
                0, 11, 5,   0, 5, 1,    0, 1, 7,    0, 7, 10,   0, 10, 11,
                1, 5, 9,    5, 11, 4,   11, 10, 2,  10, 7, 6,   7, 1, 8,
                3, 9, 4,    3, 4, 2,    3, 2, 6,    3, 6, 8,    3, 8, 9,
                4, 9, 5,    2, 4, 11,   6, 2, 10,   8, 6, 7,    9, 8, 1
        };

        // Subdivide (optional for smoother sphere)
        for (int sub = 0; sub < subdivisions; ++sub) {
            std::vector<uint32_t> newIndices;
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> midpointCache;

            auto getMidpoint = [&](uint32_t i0, uint32_t i1) -> uint32_t {
                auto key = std::make_pair(std::min(i0, i1), std::max(i0, i1));
                auto it = midpointCache.find(key);
                if (it != midpointCache.end()) {
                    return it->second;
                }

                glm::vec3 mid = glm::normalize((positions[i0] + positions[i1]) * 0.5f) * radius;
                uint32_t newIdx = positions.size();
                positions.push_back(mid);
                midpointCache[key] = newIdx;
                return newIdx;
            };

            for (size_t i = 0; i < indices.size(); i += 3) {
                uint32_t v0 = indices[i];
                uint32_t v1 = indices[i + 1];
                uint32_t v2 = indices[i + 2];

                uint32_t m01 = getMidpoint(v0, v1);
                uint32_t m12 = getMidpoint(v1, v2);
                uint32_t m20 = getMidpoint(v2, v0);

                newIndices.insert(newIndices.end(), {
                        v0, m01, m20,
                        v1, m12, m01,
                        v2, m20, m12,
                        m01, m12, m20
                });
            }

            indices = newIndices;
        }

        // Build final mesh
        mesh.vertices = positions;
        mesh.normals.reserve(positions.size());
        for (const auto& p : positions) {
            mesh.normals.push_back(glm::normalize(p));
        }
        mesh.indices = indices;

        return mesh;
    }

    void Game::initImpactInstancing()
    {
        glBindVertexArray(impactQuadVAO);

        glGenBuffers(1, &impactInstanceVBO);
        glBindBuffer(GL_ARRAY_BUFFER, impactInstanceVBO);
        glBufferData(GL_ARRAY_BUFFER,
                     kMaxImpactInstances * sizeof(ImpactInstanceGPU),
                     nullptr,
                     GL_STREAM_DRAW);

        // layout(location = 2) vec4 iPosSize;
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(ImpactInstanceGPU), (void*)offsetof(ImpactInstanceGPU, pos_size));
        glVertexAttribDivisor(2, 1);

        // layout(location = 3) vec4 iColor;
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, sizeof(ImpactInstanceGPU), (void*)offsetof(ImpactInstanceGPU, color));
        glVertexAttribDivisor(3, 1);

        // layout(location = 4) vec4 iRotLifeKind;
        glEnableVertexAttribArray(4);
        glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, sizeof(ImpactInstanceGPU), (void*)offsetof(ImpactInstanceGPU, rot_life_kind));
        glVertexAttribDivisor(4, 1);

        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindVertexArray(0);
    }

    void Game::createImpactNoiseTexture()
    {
        if (impactNoiseTexId != 0) return;

        const int W = 128;
        const int H = 128;

        std::vector<unsigned char> pixels(W * H);

        auto hash = [](uint32_t x) -> uint32_t {
            x ^= x >> 16;
            x *= 0x7feb352dU;
            x ^= x >> 15;
            x *= 0x846ca68bU;
            x ^= x >> 16;
            return x;
        };

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                uint32_t h = hash((uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u ^ 0xA53C49E5u);
                unsigned char n = (unsigned char)(h & 0xFF);
                pixels[y * W + x] = n;
            }
        }

        glGenTextures(1, &impactNoiseTexId);
        glBindTexture(GL_TEXTURE_2D, impactNoiseTexId);

        // R8 single-channel noise
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, W, H, 0, GL_RED, GL_UNSIGNED_BYTE, pixels.data());

        // Tileable behavior for scrolling UVs
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);

        // Linear is fine for smoke
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

        glGenerateMipmap(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    void Game::initMaterialRules() {
        materialRules.resize(64);

        // default
        for (auto& r : materialRules) r = {};

        // examples
        materialRules[0].mode = MaterialCollisionMode::DefaultBounce;
        materialRules[1].mode = MaterialCollisionMode::DefaultBounce;
        materialRules[2].mode = MaterialCollisionMode::DefaultBounce;
        materialRules[3].mode = MaterialCollisionMode::DefaultBounce;
        materialRules[4].mode = MaterialCollisionMode::DefaultBounce;
        materialRules[5].mode = MaterialCollisionMode::DefaultBounce;
        materialRules[6].mode = MaterialCollisionMode::DefaultBounce;


        /*materialRules[3].mode = MaterialCollisionMode::PassThroughFirstBody;
        materialRules[3].passThroughBodiesLeft = 1;

        materialRules[4].mode = MaterialCollisionMode::CollidePlayerOnly;
        materialRules[4].collideWorld = false;*/

        materialRules[7].mode = MaterialCollisionMode::StickOnWorld;
        materialRules[7].convertOnStick = true;
        materialRules[7].convertRadius = 5.0f;


        materialRules[9].mode = MaterialCollisionMode::DestroyTargetKeepFlying;
        materialRules[9].collideWorld = true;
        materialRules[9].collideBodies = true;

        materialRules[9].destroyWorldOnImpact = true;
        materialRules[9].destroyWorldSolidOnly = true;
        materialRules[9].destroyWorldToType = 0;
        materialRules[9].destroyWorldRadius = 1.5f;
    }
////----Debugging Code--------------------------------------------------------------------------------------------------------------------------

    void Game::DisplayFPSCount()
    {
        static double lastTime = 0.0;
        static int frames = 0;

        double currentTime = glfwGetTime();
        frames++;

        if (currentTime - lastTime >= 1.0) {
            double fps = frames / (currentTime - lastTime);
            frames = 0;
            lastTime = currentTime;

            std::string title = "Voxel Engine | FPS: " + std::to_string((int)fps);
            glfwSetWindowTitle(getWindow(), title.c_str());
        }
    }

////----Initialization Code---------------------------------------------------------------------------------------------------------------------

    void Game::setupInput() {
        // Track all keys we'll use
        input.trackKeys({
                                GLFW_KEY_W, GLFW_KEY_UP, GLFW_KEY_S, GLFW_KEY_DOWN,
                                GLFW_KEY_A, GLFW_KEY_LEFT, GLFW_KEY_D, GLFW_KEY_RIGHT,
                                GLFW_KEY_SPACE, GLFW_KEY_LEFT_SHIFT, GLFW_KEY_LEFT_CONTROL,
                                GLFW_KEY_TAB, GLFW_KEY_ESCAPE,GLFW_KEY_E,GLFW_KEY_R,GLFW_KEY_F,GLFW_KEY_G,
                                GLFW_KEY_1, GLFW_KEY_2, GLFW_KEY_3, GLFW_KEY_4, GLFW_KEY_5, GLFW_KEY_6,
                                GLFW_KEY_T, GLFW_KEY_Q, GLFW_KEY_I,GLFW_KEY_X,GLFW_KEY_C, GLFW_MOUSE_BUTTON_RIGHT
                        });

        // Character movement

        // Debug/UI actions
        actions.addAction("ToggleDebug", {GLFW_KEY_TAB});
        actions.addAction("DebugMode1", {GLFW_KEY_1});
        actions.addAction("DebugMode2", {GLFW_KEY_2});
        actions.addAction("DebugMode3", {GLFW_KEY_3});
        actions.addAction("DebugMode4", {GLFW_KEY_4});
        actions.addAction("DebugMode5", {GLFW_KEY_5});
        actions.addAction("DebugMode6", {GLFW_KEY_6});
        actions.addAction("Wireframe", {GLFW_KEY_T});


        actions.addAction("Escape", {GLFW_KEY_ESCAPE});




    }

    void Game::setupCamera() {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

        cameraForward = glm::vec3(0.0f, 0.0f, -1.0f);
        cameraUp      = glm::vec3(0.0f, 1.0f, 0.0f);
        cameraRight   = glm::normalize(glm::cross(cameraForward, cameraUp));
    }

    static inline int decideMaterial(int random)
    {
        //0=Stone, 1=Earth, 2 = Sand, 3 = Shatterstone, 4 = Ice, 5 = Metal, 6= Crystal,7 = Flesh, 8 = Eye, 9 = Magma
        if(random<15)
        {
            return 0;
        } else if(random<27.5)
        {
          return 6;
        }
        else if(random<40)
        {
            return 4;
        }
        else if(random<55)
        {
            return 1;
        }
        else if(random<70)
        {
            return 2;
        }
        else if(random<80)
        {
            return 3;
        }
        else if(random<90)
        {
            return 5;
        }
        else
        {
            return 7;
        }
    }

    static inline float decideMassFromMaterial(int mat)
    {

        switch (mat) {
            case 0:
                return 1.0;
                break;
            case 1:
                return 1.5;
                break;
            case 2:
                return 2.0;
                break;
            case 3:
                return 2.5;
                break;
            case 4:
                return 3.0;
                break;
            case 5:
                return 0.5;
                break;
            case 6:
                return 4.0;
                break;
            default:
                return 5.0;
                break;
        }
    }

    glm::vec3 Game::generateChunks() {
        TRACY_CPU_ZONE("Game::generateChunks");
        int FilledChunks = 0;
        std::mt19937 rng(std::random_device{}());

        float chunkWorld = CHUNK_SIZE * VOXEL_SIZE;
        float worldMax = chunkManager->radius() * chunkWorld;

        std::uniform_real_distribution<float> distPos(-worldMax * 0.9f, worldMax * 0.9f);
        std::uniform_real_distribution<float> distScale(0.75f, 1.5f*VOXEL_SIZE);
        std::uniform_real_distribution<float> distColor(0.3f, 1.0f);
        std::uniform_real_distribution<float> distMat(0.0f, 100.9f);

        std::uniform_real_distribution<float> waterDistColorR(0.0f, 0.1f);
        std::uniform_real_distribution<float> waterDistColorG(0.4f, 0.9f);
        std::uniform_real_distribution<float> waterDistColorB(0.5f, 1.0f);

        std::vector<WorldPlanet> worldPlanets;

        // Create solid planets (type 1)
        int planetCount = 7*WORLD_RADIUS_CHUNKS;

        int testMat = -1;

        WorldPlanet p;
        p.worldPos = glm::vec3(distPos(rng), distPos(rng), distPos(rng));
        p.radius = distScale(rng) * CHUNK_SIZE * VOXEL_SIZE;
        p.color = glm::vec3(distColor(rng), distColor(rng), distColor(rng));
        p.type = 1; // solid
        p.material= 0;
        if(testMat>=0)
        {
            p.material= testMat;
        }
        if(p.material==4)
        {
            p.color = glm::vec3(waterDistColorR(rng), waterDistColorG(rng), waterDistColorB(rng));
        }
        else if(p.material==5)
        {
            p.color= glm::vec3(0.0, 0.0, 1.0);
        }
        else if(p.material==7)
        {
            p.color= glm::vec3(1.0, 0.0, 0.0);
        }
        else if(p.material==8)
        {
            p.color= glm::vec3(1.0, 0.6, 0.0);
        }

        //p.material=0;
        worldPlanets.push_back(p);
        const glm::vec3 spawnPosition = p.worldPos + glm::vec3(0, VOXEL_SIZE, 0);
        for (int i = 0; i < planetCount; ++i) {
            WorldPlanet p;
            p.worldPos = glm::vec3(distPos(rng), distPos(rng), distPos(rng));
            p.radius = distScale(rng) * CHUNK_SIZE ;
            p.color = glm::vec3(distColor(rng), distColor(rng), distColor(rng));
            p.type = 1; // solid
            p.material=decideMaterial((int)distMat(rng));
            if(testMat>=0)
            {
                p.material= testMat;
            }
            if(p.material==4)
            {
                p.color = glm::vec3(waterDistColorR(rng), waterDistColorG(rng), waterDistColorB(rng));
            }
            else if(p.material==5)
            {
                p.color= glm::vec3(0.0, 0.0, 1.0);
            }
            else if(p.material==7)
            {
                p.color= glm::vec3(0.9, 0.8, 0.0);
            }
            else if(p.material==8)
            {
                p.color= glm::vec3(1.0, 0.6, 0.0);
            }
            //p.material=0;
            worldPlanets.push_back(p);
        }

        // Create water planets (type 3)

        int waterCount = 4*WORLD_RADIUS_CHUNKS ;
        for (int i = 0; i < waterCount; ++i) {
            WorldPlanet p;
            p.worldPos = glm::vec3(distPos(rng), distPos(rng), distPos(rng));
            p.radius = distScale(rng) * CHUNK_SIZE ;
            p.color = glm::vec3(distColor(rng), distColor(rng), distColor(rng));
            //p.color = glm::vec3(waterDistColorR(rng), waterDistColorG(rng), waterDistColorB(rng));
            p.type = 3;
            p.material=decideMaterial((int)distMat(rng));
            if(testMat>=0)
            {
                p.material= testMat;
            }

            if(p.material==4)
            {
                p.color = glm::vec3(waterDistColorR(rng), waterDistColorG(rng), waterDistColorB(rng));
            }
            else if(p.material==5)
            {
                p.color= glm::vec3(0.0, 0.0, 1.0);
            }
            else if(p.material==7)
            {
                p.color= glm::vec3(0.9, 0.8, 0.0);
            }
            else if(p.material==8)
            {
                p.color= glm::vec3(1.0, 0.6, 0.0);
            }

            worldPlanets.push_back(p);
        }

        // Create suns (type 2 - fire)
        std::uniform_real_distribution<float> lavaDistColorR(0.7f, 1.0f);
        std::uniform_real_distribution<float> lavaDistColorG(0.3f, 0.6f);
        std::uniform_real_distribution<float> lavaDistColorB(0.0f, 0.1f);
        std::uniform_real_distribution<float> sunScale(3.0f, 5.25f);


        int lavaCount = 2*(WORLD_RADIUS_CHUNKS/10);
        for (int i = 0; i < lavaCount; ++i) {
            WorldPlanet p;
            p.worldPos = glm::vec3(distPos(rng),distPos(rng),distPos(rng));
            p.radius = sunScale(rng) * CHUNK_SIZE ;
            p.color = glm::vec3(lavaDistColorR(rng), lavaDistColorG(rng), lavaDistColorB(rng));
            p.type = 2; // fire
            p.material = 9; // fire

            worldPlanets.push_back(p);
        }

        // Carve planets into chunks
        size_t solidVoxels = 0;

        if (sandboxMode || tutorialMode) {
            worldPlanets = buildSandboxArenaPlanets();
        }

        std::unordered_set<ChunkCoord, ChunkCoordHash> createdChunks;

        for (const auto &planet: worldPlanets) {
            // Determine which chunks this planet affects
            int minCX = worldToChunk(planet.worldPos.x - planet.radius);
            int maxCX = worldToChunk(planet.worldPos.x + planet.radius);
            int minCY = worldToChunk(planet.worldPos.y - planet.radius);
            int maxCY = worldToChunk(planet.worldPos.y + planet.radius);
            int minCZ = worldToChunk(planet.worldPos.z - planet.radius);
            int maxCZ = worldToChunk(planet.worldPos.z + planet.radius);

            for (int cx = minCX; cx <= maxCX; ++cx) {
                for (int cy = minCY; cy <= maxCY; ++cy) {
                    for (int cz = minCZ; cz <= maxCZ; ++cz) {
                        ChunkCoord coord{cx, cy, cz};

                        // Get or create chunk using MultiGridChunkManager
                        Chunk *chunk = chunkManager->getOrCreateChunk(coord);

                        if (!chunk || !chunk->voxelData) {
                            continue;
                        }

                        glm::vec3 chunkOrigin(cx * CHUNK_SIZE*VOXEL_SIZE, cy * CHUNK_SIZE*VOXEL_SIZE, cz * CHUNK_SIZE*VOXEL_SIZE);
                        bool chunkTouched = false;

                        for (int lx = 0; lx <= CHUNK_SIZE; ++lx) {
                            for (int ly = 0; ly <= CHUNK_SIZE; ++ly) {
                                for (int lz = 0; lz <= CHUNK_SIZE; ++lz) {
                                    glm::vec3 worldPos = chunkOrigin + glm::vec3(lx, ly, lz) * VOXEL_SIZE;
                                    float dist = glm::distance(worldPos, planet.worldPos);

                                    float planetDensity = planet.radius - dist;
                                    if (planet.halfExtents != glm::vec3(0.0f)) {
                                        const glm::vec3 q = glm::abs(worldPos - planet.worldPos);
                                        planetDensity = glm::min(planet.halfExtents.x - q.x,
                                                                 glm::min(planet.halfExtents.y - q.y,
                                                                          planet.halfExtents.z - q.z));
                                    }

                                    Voxel& vox = chunk->voxels(lx,ly,lz);

                                    if (planet.type == 3) {
                                        if (planetDensity > vox.fluidDensity) {
                                            vox.fluidDensity = planetDensity;
                                            vox.color = planet.color;

                                            if (planetDensity >= 0.0f) {
                                                chunk->hasFluid=true;
                                                vox.material = planet.material;
                                                chunkTouched = true;
                                            }
                                        }
                                    } else {
                                        float existingDensity = vox.density;
                                        if (planetDensity > existingDensity) {
                                            vox.density = planetDensity;
                                            vox.color = planet.color;

                                            if (planetDensity >= -1.0f) {
                                                vox.type = planet.type;
                                                vox.material = planet.material;
                                                vox.fluidDensity = -1.0f;

                                                if (planetDensity >= 0) {
                                                    solidVoxels++;
                                                    chunkTouched = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (chunkTouched) {
                            chunk->meshDirty = true;
                            chunk->lightingDirty = true;
                            FilledChunks++;
                            chunkManager->markChunkDirty(coord);
                        }
                    }
                }
            }
        }

        // Statistics
        std::cout << "Generated " << worldPlanets.size() << " planets\n";
        std::cout << "Touched " << FilledChunks << " chunks\n";
        std::cout << "Created " << solidVoxels << " solid voxels\n";

        chunkManager->forEachChunk([this](Chunk* chunk) {
            if (chunk && !chunk->isCleared && chunk->voxelData && chunk->lightingDirty) {
                rebuildChunkLights(chunk->coord);
            }
        });

        return sandboxMode || tutorialMode ? glm::vec3(0.0f, 30.0f, -60.0f) : spawnPosition;
    }

    std::vector<Game::WorldPlanet> Game::buildSandboxArenaPlanets() const
    {
        std::vector<WorldPlanet> planets;

        auto box = [&](glm::vec3 center, glm::vec3 halfExtents, int type, int material, glm::vec3 color) {
            WorldPlanet p;
            p.worldPos = center;
            p.halfExtents = halfExtents;
            p.radius = glm::max(halfExtents.x, glm::max(halfExtents.y, halfExtents.z));
            p.type = type;
            p.material = material;
            p.color = color;
            planets.push_back(p);
        };
        auto sphere = [&](glm::vec3 center, float radius, int type, int material, glm::vec3 color) {
            WorldPlanet p;
            p.worldPos = center;
            p.radius = radius;
            p.type = type;
            p.material = material;
            p.color = color;
            planets.push_back(p);
        };

        box({0.0f, -30.0f, 0.0f}, {440.0f, 30.0f, 440.0f}, 1, 0, {0.55f, 0.55f, 0.6f});

        sphere({-150.0f, 0.0f, -150.0f}, 24.0f, 1, 1, {0.45f, 0.3f, 0.2f});
        sphere({-100.0f, 0.0f, -150.0f}, 24.0f, 1, 2, {0.9f, 0.8f, 0.5f});
        sphere({-50.0f, 0.0f, -150.0f}, 24.0f, 1, 3, {0.6f, 0.6f, 0.6f});
        sphere({0.0f, 0.0f, -150.0f}, 24.0f, 1, 5, {0.7f, 0.7f, 0.75f});
        sphere({50.0f, 0.0f, -150.0f}, 24.0f, 1, 6, {0.6f, 0.3f, 0.9f});
        sphere({100.0f, 0.0f, -150.0f}, 24.0f, 1, 9, {1.0f, 0.4f, 0.1f});

        box({0.0f, 40.0f, 120.0f}, {60.0f, 40.0f, 6.0f}, 1, 3, {0.5f, 0.5f, 0.5f});
        box({-100.0f, 40.0f, 60.0f}, {8.0f, 40.0f, 8.0f}, 1, 5, {0.7f, 0.7f, 0.75f});
        box({-80.0f, 40.0f, 60.0f}, {8.0f, 40.0f, 8.0f}, 1, 5, {0.7f, 0.7f, 0.75f});
        box({-60.0f, 40.0f, 60.0f}, {8.0f, 40.0f, 8.0f}, 1, 5, {0.7f, 0.7f, 0.75f});

        sphere({60.0f, 20.0f, 40.0f}, 20.0f, 1, 0, {0.55f, 0.55f, 0.6f});

        WorldPlanet water;
        water.worldPos = {120.0f, 0.0f, -60.0f};
        water.radius = 30.0f;
        water.type = 3;
        water.material = 4;
        water.color = {0.0f, 0.6f, 0.9f};
        planets.push_back(water);

        WorldPlanet Sun;
        Sun.worldPos = {120.0f, 650.0f, -60.0f};
        Sun.radius = 100.0f;
        Sun.type = 2;
        Sun.material = 9;
        Sun.color = {1.0f, 0.65f, 0.0f};
        planets.push_back(Sun);

        return planets;
    }

    void Game::spawnSandboxEnemy(const EnemyArchetype& type)
    {
        if (!enemyManager) return;
        enemyManager->spawn(type, cameraPos + getCameraFront() * 40.0f);
    }

    void Game::renderHudCard(const char* title, const char* body, const char* hint)
    {
        const ImVec2 display = ImGui::GetIO().DisplaySize;
        ImGui::SetNextWindowPos(ImVec2(display.x - 16.0f, display.y/3), ImGuiCond_Always, ImVec2(1.0f, 0.5f));
        ImGui::SetNextWindowSize(ImVec2(460.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.72f);

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(20.0f, 16.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 10.0f));

        const ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_NoInputs |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoNav;

        if (ImGui::Begin("##HudCard", nullptr, flags)) {
            ImGui::SetWindowFontScale(1.6f);
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.82f, 0.35f, 1.0f));
            ImGui::TextWrapped("%s", title);
            ImGui::PopStyleColor();

            ImGui::Separator();

            ImGui::SetWindowFontScale(1.3f);
            ImGui::TextWrapped("%s", body);

            ImGui::SetWindowFontScale(1.0f);
            ImGui::TextDisabled("%s", hint);
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
    }

    void Game::renderTutorialPanel()
    {
        const std::string title = tutorial.title();
        const std::string text = tutorial.text();
        renderHudCard(
                title.c_str(),
                text.c_str(),
                tutorial.stage() == Tutorial::Stage::Done
                ? "Press ESC to finish the tutorial"
                : "Press ESC for tutorial options");
    }

    void Game::renderSandboxPanel()
    {
        renderHudCard(
                "Sandbox Mode",
                "This is the sandbox mode. Feel free to experiment with any in-game systems. "
                "Use the Sandbox Options in the pause menu to reset the stage, clear or spawn enemies.",
                "Press ESC to pause");
    }

    void Game::updateTutorial()
    {
        if (!tutorialStarted) {
            tutorial.start(makeTutorialSnapshot());
            tutorialStarted = true;
        }
        if (tutorial.stage() == Tutorial::Stage::Enemies && !tutorialEnemiesSpawned) {
            spawnTutorialEnemies();
            tutorialEnemiesSpawned = true;
        }
        tutorial.update(makeTutorialSnapshot());
    }

    void Game::spawnTutorialEnemies()
    {
        if (!enemyManager) return;
        const auto types = waveManager.availableEnemyTypes();
        for (size_t i = 0; i < types.size(); ++i) {
            const float angle = 6.2831853f * static_cast<float>(i) / static_cast<float>(types.size());
            const glm::vec3 offset(std::cos(angle) * 60.0f, 0.0f, std::sin(angle) * 60.0f);
            enemyManager->spawn(types[i], cameraPos + offset);
        }
    }

    TutorialSnapshot Game::makeTutorialSnapshot() const
    {
        TutorialSnapshot snapshot;
        snapshot.playerPos = cameraPos;
        snapshot.velocity = characterController ? characterController->getVelocity() : glm::vec3(0.0f);
        snapshot.castCount = castCount;
        snapshot.enemiesSpawned = tutorialEnemiesSpawned;
        if (enemyManager) {
            for (const auto& e : enemyManager->all()) {
                if (enemyManager->countsAsEnemy(e)) {
                    ++snapshot.aliveEnemies;
                }
            }
        }
        return snapshot;
    }

    void Game::setupImpactEffects()
    {
        impactShader = std::make_unique<Shader>(
                "shaders/impact_billboard.vert",
                "shaders/impact_billboard.frag"
        );

        ensureImpactQuad();
        impactParticles.reserve(512);
    }

    void Game::ensureImpactQuad()
    {
        if (impactQuadVAO != 0) return;

        const float quad[] = {
                // x, y, u, v
                -0.5f, -0.5f, 0.0f, 0.0f,
                0.5f, -0.5f, 1.0f, 0.0f,
                0.5f,  0.5f, 1.0f, 1.0f,

                -0.5f, -0.5f, 0.0f, 0.0f,
                0.5f,  0.5f, 1.0f, 1.0f,
                -0.5f,  0.5f, 0.0f, 1.0f
        };

        glGenVertexArrays(1, &impactQuadVAO);
        glGenBuffers(1, &impactQuadVBO);

        glBindVertexArray(impactQuadVAO);
        glBindBuffer(GL_ARRAY_BUFFER, impactQuadVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);

        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));

        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    void Game::setupVEffects() {
        sunBillboards.init(12);
        setupImpactEffects();
        initSpeedLinesShader();
    }


////----Simulation Code-------------------------------------------------------------------------------------------------------------------------

//------Physics-Code----------------------------------------------------------------------------------------------------------------------------

    void Game::updatePhysics() {
        TRACY_CPU_ZONE("Game::updatePhysics");

        const float fixedTimeStep = 1.0f / 60.0f;
        const int subStepCount = 10;
        const float subDt = (fixedTimeStep / (float)subStepCount);

        float localDt = deltaTime;
        localDt = glm::clamp(deltaTime, deltaTime, 1.0f / 100.0f);
        accumulator += localDt;

        while (accumulator >= fixedTimeStep) {
            glm::vec3 moveInput(0.0f);
            if (keyBindings["MoveForward"].isPressed) moveInput.z += 1.0f;
            if (keyBindings["MoveBack"].isPressed) moveInput.z -= 1.0f;
            if (keyBindings["MoveLeft"].isPressed) moveInput.x -= 1.0f;
            if (keyBindings["MoveRight"].isPressed) moveInput.x += 1.0f;

            float swimVertical = 0.0f;
            if (keyBindings["Jump"].isPressed) swimVertical += 1.0f;      // Swim up (Space)
            if (keyBindings["Crouch"].isPressed) swimVertical -= 1.0f;    // Swim down (Ctrl)

            float len = glm::length(moveInput);
            if (len > 1.0f) moveInput /= len;

            bool jump = keyBindings["Jump"].wasJustPressed;
            bool sprint = keyBindings["Sprint"].isPressed;
            bool crouch = keyBindings["Crouch"].isPressed;
            bool airSlam = keyBindings["AirReset"].isPressed;

            if (glm::length(cameraRight) > 1e-5f) {
                cameraRight = glm::normalize(cameraRight);
            } else {
                cameraRight = glm::vec3(1, 0, 0);
            }

            if (characterController->hasWorldContact()) {
                uint32_t mat = characterController->getCurrentContactMaterial();

                glm::vec3 velocity = characterController->getVelocity();
                float speed = glm::sqrt(velocity.x*velocity.x+velocity.y*velocity.y+velocity.z*velocity.z);

                switch (mat) {
                    case 9: // lava
                        break;
                    case 7: // flesh
                        if(speed>3.0f&&!characterController->getState().isSprinting)
                        {
                            g_SoundManager.playSound(SoundID::MeatStick,0.75f,1.0f,true,true,2);
                        }

                        break;
                    default:
                        if(!characterController->getState().isSprinting&&speed>3.0f)
                        {
                            g_SoundManager.playSound(SoundID::Step,1.0f,1.0f,true,true,2);
                        }
                        break;
                }
            }
            if (characterController->hasWorldContact() &&
                characterController->getLastApproachSpeed() > 6.0f * VOXEL_SIZE) {
                const glm::vec3 contactPoint = characterController->getCurrentContactPoint();
                const float sharpness = glm::clamp(
                        (0.3f - voxelPhysics->solidFractionAround(contactPoint, 1.5f * VOXEL_SIZE)) / 0.3f,
                        0.0f, 1.0f);

                if (sharpness > 0.0f && !playerSharpContactActive) {
                    registerPlayerDamage({
                                                 sharpness * 0.15f * getPlayerMaxHealth(), // tuning value
                                                 contactPoint,
                                                 (float)glfwGetTime(),
                                                 1.0f
                                         });
                }
                playerSharpContactActive = sharpness > 0.0f;
            } else {
                playerSharpContactActive = false;
            }

            glm::vec2 mouseDelta = getMouseDelta();
            for (int i = 0; i < subStepCount; ++i) {
                {
                    TRACY_CPU_ZONE("Game::updatePlayer()");
                    if (characterController->hasWorldContact()) {
                        uint32_t mat = characterController->getCurrentContactMaterial();

                        glm::vec3 velocity = characterController->getVelocity();
                        float speed = glm::sqrt(velocity.x*velocity.x+velocity.y*velocity.y+velocity.z*velocity.z);

                        switch (mat) {
                            case 9: // lava
                                registerPlayerDamage({
                                                             1.75f * deltaTime,
                                                             (-characterController->getUpDirection()),
                                                             (float)glfwGetTime(),
                                                             5.5f
                                                     });
                                break;
                            case 7: // flesh
                                registerPlayerDamage({
                                                             0.85f*deltaTime,
                                                             (-characterController->getUpDirection()),
                                                             (float)glfwGetTime(),
                                                             5.5f
                                                     });
                                moveInput *= 0.5f;
                                break;
                            default:
                                break;
                        }
                    }
                    characterController->update(subDt, moveInput, swimVertical, jump, sprint, crouch, mouseDelta, cameraForward,
                                                cameraRight, airSlam, currentPlayerMode == PlayerMode::GHOST);
                }
                jump = false;
            }

            std::vector<uint64_t> removedBodyIds;
            {
                TRACY_CPU_ZONE("Game::updateBodies()");
                if (voxelPhysics) voxelPhysics->update(localDt, removedBodyIds);
            }

            // ---- Spell triggers ------------------------------------------------
            if (voxelPhysics) {
                TRACY_CPU_ZONE("Game::spellTriggers");
                struct Fired {
                    std::shared_ptr<const SpellPayload> payload;
                    glm::vec3 point, normal, velocity;
                    uint32_t material;
                    glm::vec3 tint;
                    float anchorExtent = 0.0f;
                };
                std::vector<Fired> fired;
                std::vector<uint64_t> consumed;

                for (const auto& owned : voxelPhysics->getBodies()) {
                    VoxelPhysicsBody* body = owned.get();
                    if (!body || !body->active) continue;

                    const bool contact = body->contactPending;
                    body->contactPending = false;

                    if (!body->payload) {
                        if (body->shattered) consumed.push_back(body->id);
                        continue;
                    }
                    const SpellPayload& payload = *body->payload;
                    body->triggerAge += localDt;
                    const bool stopped = body->stuck || body->shattered ||
                                         (!body->isAnchor && !body->orbitActive && body->triggerAge > 0.2f &&
                                          glm::length(body->velocity) < 0.5f);

                    bool fire = false;
                    switch (payload.trigger) {
                        case SpellTrigger::Timer:
                            fire = body->triggerAge >= payload.delay;
                            break;
                        case SpellTrigger::Collisions:   // a stopped spell cannot collide again
                            fire = body->contactCount >= payload.collisions || stopped;
                            break;
                        case SpellTrigger::Material:
                            fire = contact && body->contactMaterial == payload.material;
                            if (!fire && stopped) {       // wrong material: behave like a normal spell
                                body->payload.reset();
                                if (body->shattered) consumed.push_back(body->id);
                                continue;
                            }
                            break;
                        default:
                            break;
                    }
                    if (!fire) continue;

                    Fired event{body->payload, body->position, glm::vec3(0.0f), body->velocity,
                                static_cast<uint32_t>(body->material),
                                body->ownerSpell ? body->ownerSpell->formationColor : glm::vec3(0.8f)};
                    if (contact || (stopped && body->contactCount > 0)) {
                        event.point = body->contactPoint;
                        event.normal = body->contactNormal;
                        event.velocity = body->contactVelocity;
                        if (body->contactMaterial != 0xFFFFFFFFu) event.material = body->contactMaterial;
                    }
                    if (body->isAnchor) {   // the effect is centred on the anchor
                        event.point = body->position;
                        if (!contact) event.normal = characterController->getUpDirection();
                        event.anchorExtent = body->anchorExtent;
                    }
                    fired.push_back(event);
                    consumed.push_back(body->id);
                }

                // Remove first: effects must not see (or re-trigger) the spent spell
                for (const uint64_t id : consumed) {
                    if (auto* body = voxelPhysics->getBodyById(id)) {
                        if (body->ownerSpell) body->ownerSpell->physicsBody = nullptr;
                        voxelPhysics->removeBody(id);   // the spell despawns, leaving no voxels
                    }
                }

                for (const Fired& e : fired) {
                    const SpellPayload& payload = *e.payload;
                    const float radius = payload.radius;
                    const glm::vec3 up = characterController->getUpDirection();
                    const glm::vec3 normal = glm::length(e.normal) > 0.5f ? glm::normalize(e.normal) : up;

                    spawnImpactEffect(e.point, normal, 2.0f, 200.0f, e.tint);
                    spellVfx.spawn(e.point, radius, spellEffectColor(payload.reaction),
                                   (float)glfwGetTime());

                    const auto blast = [&](float carveStrength) {
                        const float power = radius / (4.0f * VOXEL_SIZE);   // tuning values
                        if (enemyManager) {
                            std::vector<uint64_t> targets;
                            for (auto& enemy : enemyManager->all()) {
                                const auto* target = voxelPhysics->getBodyById(enemy.inst.bodyId);
                                if (target && enemy.inst.hp > 0.0f &&
                                    glm::distance(target->position, e.point) < radius + target->radius) {
                                    targets.push_back(target->id);
                                }
                            }
                            for (const uint64_t id : targets) {
                                enemyManager->applyDamageSphere(id, e.point, radius, carveStrength,
                                                                120.0f * power);
                            }
                        }
                        const glm::vec3 toPlayer = characterController->getPosition() - e.point;
                        const float distance = glm::length(toPlayer);
                        if (distance < radius) {   // your own blasts hurt you too
                            registerPlayerDamage({
                                    getPlayerMaxHealth() * 0.2f * (1.0f - 0.5f * distance / radius),
                                    toPlayer,
                                    (float)glfwGetTime(),
                                    5.5f
                            });
                        }
                    };

                    switch (payload.reaction) {
                        case SpellReaction::DamageBurst:
                            blast(0.0f);
                            break;
                        case SpellReaction::Explosion:
                            blast(3.0f);
                            convertSolidWorldToType(e.point, radius, 0);
                            break;
                        case SpellReaction::Convert:      // same as the ConvertToFluid ability
                            convertSolidWorldToType(e.point, radius, 3);
                            break;
                        case SpellReaction::Expand:       // same as the ExpandFluid ability
                            convertEmptyWorldToMaterial(e.point, radius, e.material);
                            convertEmptyWorldToType(e.point, radius, 3);
                            break;
                        case SpellReaction::Cast: {
                            if (!spellSystem) break;
                            SpellDefinition child;
                            child.shape = payload.castShape;
                            child.motion = payload.castMotion;
                            child.scale = payload.castScale;
                            child.materials = payload.materials;

                            glm::vec3 direction = glm::length(e.velocity) > 0.5f
                                                  ? glm::normalize(e.velocity) : normal;
                            if (glm::dot(direction, e.normal) < 0.0f)
                                direction = glm::reflect(direction, normal);

                            auto resolved = resolveSpellDefinition(child, e.point, direction, up);
                            if (child.motion != SpellMotion::Orbit && glm::length(e.normal) > 0.5f) {
                                resolved.formation.center +=
                                        normal * (resolved.formation.getBoundingRadius() *
                                                  (child.motion == SpellMotion::Static ? 0.5f : 1.0f) +
                                                  e.anchorExtent + VOXEL_SIZE);
                            }
                            resolved.formation.childCast = true;
                            positionOrbitFormation(resolved, direction, up);   // orbits the trigger point
                            spellSystem->castDefinition(resolved, direction);
                            break;
                        }
                        default:
                            break;
                    }
                }
            }

            accumulator -= fixedTimeStep;
        }
    }

    void Game::onPlayerBodyCollision(gl3::VoxelPhysicsBody* body,
                                     const glm::vec3& hitPos,
                                     const glm::vec3& hitNormal,
                                     float playerSpeed)
    {
        if (!body) return;

        for(auto &enemy: enemyManager->all())
        {
            if(body==enemy.inst.body)
            {
                registerPlayerDamage({
                                             10.0f,
                                             cameraPos-body->position,
                                             (float)glfwGetTime(),
                                             5.5f
                                     });
                g_SoundManager.playSound(SoundID::PlayerDamage);
                body->position-=body->velocity*glm::vec3(1);
                return;
            }
        }

        const glm::vec3 playerPos = cameraPos;

        const float velLen = glm::length(body->velocity);
        if (velLen < 0.0001f) return; // too slow => ignore

        const glm::vec3 velDir = body->velocity / velLen;

        glm::vec3 toPlayer = playerPos - hitPos;
        const float toPlayerLen = glm::length(toPlayer);
        if (toPlayerLen < 0.0001f) return;

        const glm::vec3 toPlayerDir = toPlayer / toPlayerLen;

        // +1 = moving directly toward player, 0 = sideways, -1 = moving away
        const float approach = glm::dot(velDir, toPlayerDir);

        // Tune this: 0.5 means within ~60 degrees of directly toward player
        constexpr float kApproachThreshold = 0.25f;

        //if (approach < kApproachThreshold) {
          //  return;
        //}

        // Optional: scale damage by approach so grazing hits do less
        const float approach01 = glm::clamp((approach - kApproachThreshold) / (1.0f - kApproachThreshold), 0.0f, 1.0f);

        float hitSpeed = velLen / 400.0f;

        // Your original damage
        float dmg = glm::sqrt(body->mass * hitSpeed);
        const bool tipFirstSpear = body->ownerSpell &&
                                   body->ownerSpell->formationParams.type == FormationType::SPEAR &&
                                   body->useAxisProbes &&
                                   glm::dot(body->probeAxis, velDir) > 0.7f;
        if (tipFirstSpear) dmg *= 2.0f; // tuning value; sharp bonus

        // Apply approach scaling (comment out if you want full damage once threshold passes)
        //dmg *= approach01;
        dmg = glm::min(dmg,getPlayerMaxHealth()/10);
        dmg= glm::max(dmg,getPlayerMaxHealth()/20);
        registerPlayerDamage({
                                     dmg,
                                     cameraPos-body->position,
                                     (float)glfwGetTime(),
                                     5.5f
                             });
        body->velocity=-body->velocity*0.75f;


        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        uint64_t spellId = (uint64_t)(uintptr_t)body->userData;
        if (auto* spell = spellSystem->findSpellById(spellId)) {
            float mass = spell->physicsBody ? spell->physicsBody->mass : 1.0f;

            float craterStrength = glm::sqrt((hitSpeed * mass)) / 30.0f;
            float spellRadius = glm::max(spell->physicsBody->radius, 0.001f);
           // createCraterAtPosition(hitPos, craterStrength, spellRadius);

            // Estimate removed voxels from crater strength
            //float removedVoxelEstimate = craterStrength * 40.0f;

            glm::vec3 tint = spell->formationColor;
            if (glm::length(tint) < 0.001f) {
                tint = glm::vec3(0.45f, 0.45f, 0.45f);
            }
            glm::vec3 variance = glm::vec3(dist(rng));
            tint+=(spell->formationColor/glm::vec3(10));
            tint+=variance;
            if(body->impactVfxCooldown<=0)
            {
                body->impactVfxCooldown=2.0f;
                spawnImpactEffect(hitPos, hitNormal, hitSpeed, 100, tint);

            }
        }
    }

    void Game::onBodyBodyCollision(gl3::VoxelPhysicsBody* bodyA,
                                   gl3::VoxelPhysicsBody* bodyB,
                                   const glm::vec3& hitPos,
                                   const glm::vec3& hitNormal,
                                   float impactSpeed, float normalImpactSpeed)
    {
        if (!bodyA || !bodyB) return;

        CollisionDecision dA = decideCollisionResponse(*bodyA, bodyB, hitPos,  hitNormal,  impactSpeed);
        CollisionDecision dB = decideCollisionResponse(*bodyB, bodyA, hitPos, -hitNormal, impactSpeed);

        if (dA.stick) {
            bodyA->stuck = true;
            bodyA->stuckToBodyId = bodyB->id;
            bodyA->velocity = glm::vec3(0.0f);
            bodyA->angularVelocity = glm::vec3(0.0f);
            bodyA->stuckOffset = bodyA->position - bodyB->position;
        }
        if (dB.stick) {
            bodyB->stuck = true;
            bodyB->stuckToBodyId = bodyA->id;
            bodyB->velocity = glm::vec3(0.0f);
            bodyB->angularVelocity = glm::vec3(0.0f);
            bodyB->stuckOffset = bodyB->position - bodyA->position;
        }

        if (dA.ignoreCollision && dB.ignoreCollision) return;

        if (dA.ignoreCollision && bodyA->bodiesCanPassThrough > 0) bodyA->bodiesCanPassThrough--;
        if (dB.ignoreCollision && bodyB->bodiesCanPassThrough > 0) bodyB->bodiesCanPassThrough--;

        if(bodyA->material==9&&bodyB->material!=9)
        {
            bodyB->payload.reset();
            bodyB->shattered = true;   // removed after the physics step
            return;
        }
        if(bodyB->material==9&&bodyA->material!=9)
        {
            bodyA->payload.reset();
            bodyA->shattered = true;   // removed after the physics step
            return;
        }

        auto applySpearSharpHit = [&](gl3::VoxelPhysicsBody* spearBody,
                                      gl3::VoxelPhysicsBody* target,
                                      const glm::vec3& normalIntoTarget)
        {
            if (!spearBody || !target || !spearBody->useAxisProbes) return;
            if (!spearBody->ownerSpell ||
                spearBody->ownerSpell->formationParams.type != FormationType::SPEAR) return;

            const float speed = glm::length(spearBody->velocity);
            if (speed < 1e-6f) return;
            if (glm::dot(spearBody->probeAxis, spearBody->velocity / speed) < 0.7f) return;

            const float power = calculateImpactPower(spearBody->mass, normalImpactSpeed);
            if (power <= 0.0f) return;

            const glm::vec3 tip = spearBody->position +
                                  spearBody->probeAxis * (spearBody->probeLength * 0.5f);

            if (enemyManager) {
                enemyManager->applyDamageSphere(
                        target->id,
                        tip,
                        0.5f * VOXEL_SIZE,
                        0.0f,
                        power * 900.0f); // tuning value (spears fly slower now); bonus on top of normal impact
            }
        };

        applySpearSharpHit(bodyA, bodyB, -hitNormal);
        applySpearSharpHit(bodyB, bodyA, hitNormal);

        auto applyDamageToOneBody = [&](gl3::VoxelPhysicsBody* self,
                                        gl3::VoxelPhysicsBody* other,
                                        bool ignoreThisSide)
        {
            if (!self || !other || ignoreThisSide) return;

            const float power = calculateImpactPower(other->mass, normalImpactSpeed);
            if (power <= 0.0f) return;

            const float damageRadius = glm::clamp(
                    other->radius * (0.5f + 0.25f * std::sqrt(power)),
                    0.5f * VOXEL_SIZE,
                    8.0f * VOXEL_SIZE
            );

            const float carveStrength = glm::clamp(power * 2.0f, 0.2f, 8.0f);
            const float healthDamage = power * 120.0f;

            if (enemyManager) {
                enemyManager->applyDamageSphere(
                        self->id,
                        hitPos,
                        damageRadius,
                        carveStrength,
                        healthDamage
                );
            }

            SpellEffect* spell = self->ownerSpell;
            if (!spell) {
                uint64_t spellId = static_cast<uint64_t>(
                        reinterpret_cast<uintptr_t>(self->userData)
                );
                spell = spellSystem ? spellSystem->findSpellById(spellId) : nullptr;
            }

            if (spell && spell->physicsBody) {
                const glm::vec3 localHit = spell->destruct.worldToLocal(
                        hitPos,
                        spell->center,
                        spell->physicsBody->orientation
                );

                spell->destruct.volume.carveSphere(
                        localHit,
                        damageRadius,
                        carveStrength
                );
                spell->destruct.meshDirty = true;
            }
        };

        applyDamageToOneBody(bodyA, bodyB, dA.ignoreCollision);
        applyDamageToOneBody(bodyB, bodyA, dB.ignoreCollision);

        if (impactSpeed < 500.0f) {
            spawnImpactEffect(hitPos, hitNormal, impactSpeed, 100.0f, glm::vec3(0.45f));
            return;
        }

        if (dA.stick || dB.stick) return;

        if(bodyA->mass<bodyB->mass)
        {
            SoLoud::handle h = g_SoundManager.playSound3D(
                    SoundID::CollisionBreak,
                    hitPos,
                    glm::sqrt(impactSpeed)/100,  // volume
                    1.0f   // pitch
            );

            std::mt19937 rng(std::random_device{}());
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

            uint64_t spellId = (uint64_t)(uintptr_t)bodyA->userData;
            if (auto* spell = spellSystem->findSpellById(spellId)) {
                float mass = spell->physicsBody ? spell->physicsBody->mass : 1.0f;

                float craterStrength = glm::sqrt((impactSpeed * glm::pow(mass,1)*spell->physicsBody->radius)) / 30.0f;
                float spellRadius = glm::max(spell->physicsBody->radius, 0.001f);

                // Estimate removed voxels from crater strength
                float removedVoxelEstimate = craterStrength * 40.0f;

                /*glm::vec3 tint = spell->formationColor;
                if (glm::length(tint) < 0.001f) {
                    tint = glm::vec3(0.45f, 0.45f, 0.45f);
                }*/
                glm::vec3 tint = glm::vec3(0.45f, 0.45f, 0.45f);
                glm::vec3 variance = glm::vec3(dist(rng));
                tint+=(spell->formationColor/glm::vec3(10));
                tint+=variance;

                const float kMinSplitSpeed = 30.0f;
                const size_t kMinSplitVoxels = 15   ;

                if (auto* spell = spellSystem->findSpellById(spellId)) {
                    bool canSplit = impactSpeed > kMinSplitSpeed
                                    && spell->splitCooldown <= 0.0f
                                    && spell->destruct.volume.isInitialized()
                                    && spellSystem->countSolidCorners(spell->destruct.volume) > kMinSplitVoxels;
                    if (canSplit) {
                        /*spellSystem->splitDestructibleObject(spell->destruct, *spell->physicsBody,
                                                             hitPos, hitNormal, 1.0f, glm::sqrt(impactSpeed)/10.0f);*/
                    }
                }
                spawnImpactEffect(hitPos, hitNormal, impactSpeed, removedVoxelEstimate, tint);
            }
        }
        else if(bodyB->mass<bodyA->mass)
        {
            SoLoud::handle h = g_SoundManager.playSound3D(
                    SoundID::CollisionBreak,
                    hitPos,
                    glm::sqrt(impactSpeed)/100,  // volume
                    1.0f   // pitch
            );

            std::mt19937 rng(std::random_device{}());
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

            uint64_t spellId = (uint64_t)(uintptr_t)bodyA->userData;
            if (auto* spell = spellSystem->findSpellById(spellId)) {
                float mass = spell->physicsBody ? spell->physicsBody->mass : 1.0f;

                float craterStrength = glm::sqrt((impactSpeed * glm::pow(mass,1)*spell->physicsBody->radius)) / 30.0f;
                float spellRadius = glm::max(spell->physicsBody->radius, 0.001f);

                // Estimate removed voxels from crater strength
                float removedVoxelEstimate = craterStrength * 40.0f;

                /*glm::vec3 tint = spell->formationColor;
                if (glm::length(tint) < 0.001f) {
                    tint = glm::vec3(0.45f, 0.45f, 0.45f);
                }*/
                glm::vec3 tint = glm::vec3(0.45f, 0.45f, 0.45f);
                glm::vec3 variance = glm::vec3(dist(rng));
                tint+=(spell->formationColor/glm::vec3(10));
                tint+=variance;

                const float kMinSplitSpeed = 30.0f;
                const size_t kMinSplitVoxels = 15   ;

                if (auto* spell = spellSystem->findSpellById(spellId)) {
                    bool canSplit = impactSpeed > kMinSplitSpeed
                                    && spell->splitCooldown <= 0.0f
                                    && spell->destruct.volume.isInitialized()
                                    && spellSystem->countSolidCorners(spell->destruct.volume) > kMinSplitVoxels;
                    if (canSplit) {
                      /*  spellSystem->splitDestructibleObject(spell->destruct, *spell->physicsBody,
                                                             hitPos, hitNormal, 1.0f, glm::sqrt(impactSpeed)/10.0f);*/
                    }
                }
                spawnImpactEffect(hitPos, hitNormal, impactSpeed, removedVoxelEstimate, tint);
            }
        }
    }

void Game::updateDeltaTime() {
    float frameTime = glfwGetTime();
    deltaTime = deltaTime = frameTime - lastFrameTime;
    lastFrameTime = frameTime;
}

//------Lighting-Code---------------------------------------------------------------------------------------------------------------------------

void Game::refreshMergedEmissiveBillboards()
{
        TRACY_CPU_ZONE("Game::refreshMergedEmissiveBillboards");

        emissiveBillboards.clear();
        chunkRenderer->collectMergedEmissiveBillboards(emissiveBillboards);
        emissiveBillboardsDirty = false;
}

void Game::rebuildChunkLights(const ChunkCoord &coord) {
ZoneScoped;
Chunk *chunk = chunkManager->getOrCreateChunk(coord);
if (!chunk) return;
    if (!chunk->voxelData) {
        chunk->emissiveLights.clear();
        chunk->lightingDirty = false;
        return;
    }

chunk->emissiveLights.clear();

// chunk origin in world units
glm::vec3 chunkOrigin(
        coord.x * CHUNK_SIZE * gl3::VOXEL_SIZE,
        coord.y * CHUNK_SIZE * gl3::VOXEL_SIZE,
        coord.z * CHUNK_SIZE * gl3::VOXEL_SIZE
);

// Cluster emissive voxels within this chunk
glm::vec3 sumPos(0.0f);
glm::vec3 sumColor(0.0f);
int count = 0;

for (int x = 0; x <= CHUNK_SIZE; ++x) {
    for (int y = 0; y <= CHUNK_SIZE; ++y) {
        for (int z = 0; z <= CHUNK_SIZE; ++z) {
            const auto &vox = chunk->voxels(x,y,z);
            if (vox.type == 2) { // Fire / emissive voxel
                glm::vec3 voxelWorldPos = chunkOrigin + glm::vec3((float)x, (float)y, (float)z) * gl3::VOXEL_SIZE;
                sumPos += voxelWorldPos;
                sumColor += vox.color;
                ++count;
            }
        }
    }
}

if (count > 0) {
    VoxelLight light;
    light.pos = sumPos / float(count);
    light.color = sumColor / float(count);
    light.intensity = float(count) * 65.0f;
    light.id = makeLightID(coord.x, coord.y, coord.z);

    chunk->emissiveLights.push_back(light);
}

chunk->lightingDirty = false;
chunkManager->updateEmissiveMembership(*chunk);
}

uint32_t Game::makeLightID(int cx, int cy, int cz) {
// Simple hash function for light ID
return ((cx & 0xFFF) << 20) | ((cy & 0xFFF) << 8) | (cz & 0xFF);
}


////----Input Code------------------------------------------------------------------------------------------------------------------------------

void Game::updateImpactEffects(float dt)
{
    TRACY_CPU_ZONE("Game::updateImpactEffects");

    for (auto& p : impactParticles) {
    if (!p.active) continue;

    p.age += dt;
    if (p.age >= p.lifetime) {
        p.active = false;
        continue;
    }

    // Basic motion
    p.position += p.velocity * dt;

    // Drag
    p.velocity *= 0.96f;

    // Gentle upward drift for smoke
    if (p.kind == 0) {
        p.velocity += glm::vec3(0.0f, 0.35f * VOXEL_SIZE, 0.0f) * dt;
    }

    p.rotation += p.rotationSpeed * dt;
}

// compact occasionally
impactParticles.erase(
        std::remove_if(impactParticles.begin(), impactParticles.end(),
                       [](const ImpactParticle& p) { return !p.active; }),
        impactParticles.end()
);
}


void Game::update() {
    TRACY_CPU_ZONE("Game::update()");

    // Update merged lights occasionally (CPU) + upload to GPU
    /*if (frameCounter % 283 == 0) {
        TRACY_CPU_ZONE("Game::updateSpacialHash()");
        chunkRenderer->updateLightSpatialHash();
        emissiveBillboardsDirty = true;
    }*/

    updateAdaptiveChunkBudget(deltaTime);

    const float elapsed = glm::max(deltaTime, 0.0f);

    lightingElapsed += elapsed;
    lightIndexElapsed += elapsed;
    dirtyQueueElapsed += elapsed;
    chunkMaintenanceElapsed += elapsed;

    if (lightingElapsed >= 4.0f) {
        lightingElapsed = 0.0f;

        bool changed = false;

        chunkManager->forEachChunk([&](gl3::Chunk* chunk) {
            if (!chunk || chunk->isCleared ||
                !chunk->voxelData || !chunk->lightingDirty) {
                return;
            }

            const auto previous = chunk->emissiveLights;

            rebuildChunkLights(chunk->coord);
            chunk->lightingDirty = false;

            if (previous.size() != chunk->emissiveLights.size()) {
                changed = true;
                return;
            }

            for (size_t i = 0; i < previous.size(); ++i) {
                const auto& a = previous[i];
                const auto& b = chunk->emissiveLights[i];

                if (a.id != b.id ||
                    a.pos != b.pos ||
                    a.color != b.color ||
                    a.intensity != b.intensity) {
                    changed = true;
                    break;
                }
            }
        });

        if (changed) {
            TRACY_CPU_ZONE("Game::Changed, Update Lighting");

            chunkRenderer->updateLightSpatialHash();
            chunkRenderer->uploadMergedLightsToGPU();
            lightIndicesDirty = true;
            emissiveBillboardsDirty = true;
        }
    }

    if (dirtyQueueElapsed >= 3.5f) {
        dirtyQueueElapsed = 0.0f;
        TRACY_CPU_ZONE("Game::Purge Stale Chunks");

        chunkManager->purgeStaleDirtyChunks([&](const ChunkCoord& coord) {
            return shouldKeepChunkResident(
                    coord.x,
                    coord.y,
                    coord.z,
                    getCameraFront(),
                    RenderingRange + 2
            );
        });
    }

    if (emissiveBillboardsDirty) {
        TRACY_CPU_ZONE("Game::Refresh Billboards");
        refreshMergedEmissiveBillboards();
    }
    {
        TRACY_CPU_ZONE("Game::RebuildSolidAndFluidMeshes");

        const glm::vec3 rebuildCameraPos = characterController->getPosition();

        const float aspect = (windowHeight == 0)
                             ? static_cast<float>(windowWidth)
                             : static_cast<float>(windowWidth) / static_cast<float>(windowHeight);

        const glm::vec3 velocity = characterController->getVelocity();
        const float speed = glm::length(velocity);

        const glm::mat4 projection = glm::perspective(
                glm::radians(
                        (45.0f * (1.0f + smoothedFovSpeed / (characterController->settings.terminalVelocity / 4.0f)))
                        * settings.fov
                ),
                aspect,
                nearPlane,
                farPlane
        );

        const glm::mat4 view = glm::lookAt(
                cameraPos,
                cameraPos + getCameraFront(),
                getCameraUp()
        );

        const glm::mat4 pv = projection * view;

        chunkRenderer->updateLodTransitions(deltaTime);

        chunkManager->rebuildDirtyChunks(
        [this](Chunk *chunk) {
                    TRACY_CPU_ZONE("Game::rebuild Dirty Chunks()");
                    float dist = glm::distance(
                            chunkManager->getChunkMin(chunk->coord) + glm::vec3(CHUNK_SIZE * VOXEL_SIZE * 0.5f),
                            cameraPos
                    );

                    int lod = 0;
                    if (dist > lodDistance3) lod = 3;
                    else if (dist > lodDistance2) lod = 2;
                    else if (dist > lodDistance1) lod = 1;

                    const bool wasValid = chunk->gpuCache.isValid;
                    const bool rebuilt = chunkRenderer->tryRebuildChunkMeshes(chunk, lod);

                    if (rebuilt && !wasValid && chunk->gpuCache.isValid) {
                        lightIndicesDirty = true;
                    }

                    return rebuilt;                },
                cameraPos,
                pv
        );
    }

// per-chunk light index buffer
    if (lightIndicesDirty || lightIndexElapsed >= 0.5f) {
        TRACY_CPU_ZONE("Game::buildAndUploadChunkLightIndexBuffer()");

        lightIndicesDirty = false;
        lightIndexElapsed = 0.0f;

        chunkRenderer->buildAndUploadChunkLightIndexBuffer(
                worldToChunk(cameraPos.x),
                worldToChunk(cameraPos.y),
                worldToChunk(cameraPos.z),
                RenderingRange
        );
    }

    if (getPlayerHealth() <= 0) {
        requestSceneChange(SceneId::MainMenu);
        SoLoud::handle musicHandle = g_SoundManager.playMusic(SoundID::MainMenuTheme, true, 1.0f);
    }
    {
        const glm::vec3 playerPos = characterController->getPosition();
        const float chunkWorld = CHUNK_SIZE * VOXEL_SIZE;
        const glm::vec3 worldMin(-chunkManager->radius() * chunkWorld);
        const glm::vec3 worldMax((chunkManager->radius() + 1) * chunkWorld);

        const glm::vec3 outside = glm::max(
                glm::max(worldMin - playerPos, playerPos - worldMax),
                glm::vec3(0.0f)
        );

        const float distanceOutside = glm::max(outside.x, glm::max(outside.y, outside.z));

        if (distanceOutside > 0.0f) {
            const float damagePerSecond = 2.25f * distanceOutside / chunkWorld;

            g_SoundManager.playSound(SoundID::Suffocate);
            registerPlayerDamage({
                                         damagePerSecond * deltaTime,
                                         playerPos,
                                         static_cast<float>(glfwGetTime()),
                                         5.5f
                                 });
        }

        TRACY_CPU_ZONE("SunBurns()");
        chunkManager->forEachEmissiveChunk([this](Chunk *chunk) {
            VoxelLight best{
                    glm::vec3(0, 0, 0),
                    1.0f,
                    glm::vec3(0, 0, 0),
                    0
            };
            for (auto &light: chunk->emissiveLights) {
                if (light.intensity > best.intensity) {
                    best = light;
                }
            }
            float bestGravity = 0;
            for (auto &light: chunk->emissiveLights) {
                glm::vec3 dist = (cameraPos - light.pos);
                float distsq = glm::sqrt(dist.x * dist.x + dist.y * dist.y + dist.z * dist.z);
                if (distsq < std::sqrt(light.intensity) * 0.15f) {
                    registerPlayerDamage({
                                                 deltaTime * 0.25f * distsq * (glm::sqrt(light.intensity * 0.00001f)),
                                                 dist,
                                                 (float) glfwGetTime(),
                                                 5.5f
                                         });
                    g_SoundManager.playSound(SoundID::Fire);
                }
                float gravity = glm::pow(light.intensity, 2.0f) / distsq;
                if (gravity > bestGravity && !characterController->isSurfaceAdhered()) {
                    bestGravity = gravity;
                    best = light;
                    characterController->setGravityIntensity(gravity);
                }
            }
            if (best.pos != characterController->settings.lastGravPoint && !characterController->isSurfaceAdhered()) {
                characterController->settings.lastGravPoint = best.pos;
                glm::vec3 gravDir = glm::normalize(best.pos - cameraPos);
                characterController->setGravityDirection(gravDir);
            }
        });

        {
            TRACY_CPU_ZONE("Game::UpdateSpellDamage()");
            for (auto &spell: spellSystem->spells()) {
                if (spell.physicsBody && spell.physicsBody->material == 9) {
                    glm::vec3 dist = (cameraPos - spell.physicsBody->position);
                    float distsq = glm::sqrt(dist.x * dist.x + dist.y * dist.y + dist.z * dist.z);
                    if (distsq < (spell.radius * 1.5f)) {
                        registerPlayerDamage({
                                                     deltaTime * 0.25f * distsq *
                                                     (glm::sqrt(spell.physicsBody->radius * 0.01f)),
                                                     dist,
                                                     (float) glfwGetTime(),
                                                     5.5f
                                             });
                    }
                }
            }
        }
    }

    {
        TRACY_CPU_ZONE("UpdateInput()");
        input.update(window);
        actions.update(input);
        keyBindings.update(window);
    }

// Now use clean, readable input checks
    if (actions["Escape"].wasJustPressed && !keyBindings.swallowedEscape()) {
        // glfwSetWindowShouldClose(window, true);
    }

    if (actions["ToggleDebug"].wasJustPressed) {
        DebugMode1 = !DebugMode1;
        activeSpellMat = 0;
        std::cout << "Debug mode: " << (DebugMode1 ? "ON" : "OFF") << "\n";

        // Optional: Update shaders like before
        if (DebugMode1) {
            voxelShader = std::make_unique<Shader>("shaders/voxel.vert", "shaders/voxel_debug.frag");
            activeDebugMode = 0;
        } else {
            DebugMode2 = false;
            voxelShader = std::make_unique<Shader>("shaders/voxel.vert", "shaders/voxel.frag");
        }
    }

    if (actions["DebugMode1"].wasJustPressed && DebugMode1) {
        activeDebugMode = 1;
    } else if (actions["DebugMode1"].wasJustPressed) {
        activeSpellMat = 1;
    }
    if (actions["DebugMode2"].wasJustPressed && DebugMode1) {
        activeDebugMode = 2;
    } else if (actions["DebugMode2"].wasJustPressed) {
        activeSpellMat = 2;
    }
    if (actions["DebugMode3"].wasJustPressed && DebugMode1) {
        activeDebugMode = 3;
    } else if (actions["DebugMode3"].wasJustPressed) {
        activeSpellMat = 3;
    }
    if (actions["DebugMode4"].wasJustPressed && DebugMode1) {
        activeDebugMode = 4;
    } else if (actions["DebugMode4"].wasJustPressed) {
        activeSpellMat = 4;
    }
    if (actions["DebugMode5"].wasJustPressed && DebugMode1) {
        activeDebugMode = 5;
    } else if (actions["DebugMode5"].wasJustPressed) {
        activeSpellMat = 5;
    }
    if (actions["DebugMode6"].wasJustPressed && DebugMode1) {
        activeDebugMode = 6;
    } else if (actions["DebugMode6"].wasJustPressed) {
        activeSpellMat = 9;
    }
    if (actions["Wireframe"].wasJustPressed && DebugMode1) {
        DebugMode2 = !DebugMode2;
    }

    const char* castActions[] = {
            "CastSlot1",
            "CastSlot2",
            "CastSlot3"
    };

    for (std::size_t slot = 0; slot < spellcraftLoadout.size(); ++slot) {
        if (keyBindings[castActions[slot]].wasJustReleased && spellSystem) {
            spellSystem->castDefinition(
                    resolvePlayerSpell(slot),
                    getCameraFront()
            );
            ++castCount;
        }
    }


    if (keyBindings["Teleport"].wasJustReleased && skillTree.GetPage(3).skills[6].level > 0) {
        RayCastResult hit = rayCastFromCamera(1000.0f);
        if (hit.hit && hit.voxelMat == 6u) {
            std::cout << "Teleport Triggered\n";
            characterController->setPosition(hit.hitPosition);
        }
    }

    if (keyBindings["Pull"].wasJustReleased &&
        skillTree.GetPage(3).skills[0].level > 0) {

        const float maxDistance = 1500.0f;
        const float step = VOXEL_SIZE * 0.25f;
        const float pullSpeed = 80.0f * VOXEL_SIZE;
        const glm::vec3 origin = cameraPos;
        const glm::vec3 direction = getCameraFront();
        const glm::vec3 playerPosition = characterController->getPosition();

        bool hitWorld = false;
        float worldDistance = maxDistance;
        glm::vec3 worldHit(0.0f);

        for (float distance = 0.0f; ; distance += step) {
            const float sampleDistance = glm::min(distance, maxDistance);
            const glm::vec3 sample = origin + direction * sampleDistance;

            if (sampleDensityAtWorld(sample) > 0.0f) {
                hitWorld = true;
                worldDistance = sampleDistance;
                worldHit = sample;
                break;
            }

            if (sampleDistance >= maxDistance) break;
        }

        VoxelPhysicsBody* closestBody = nullptr;
        float closestDistance = worldDistance;

        for (const auto& candidate : voxelPhysics->getBodies()) {
            VoxelPhysicsBody* body = candidate.get();
            if (!body || !body->active || body->isAnchor || body->radius <= 0.0f) continue;

            const glm::vec3 offset = origin - body->position;
            const float b = glm::dot(offset, direction);
            const float discriminant =
                    b * b - glm::dot(offset, offset) + body->radius * body->radius;

            if (discriminant < 0.0f) continue;

            const float root = std::sqrt(discriminant);
            float distance = -b - root;

            if (distance < 0.0f) {
                distance = -b + root;
            }

            if (distance >= 0.0f && distance < closestDistance) {
                closestDistance = distance;
                closestBody = body;
            }
        }

        if (closestBody) {
            const glm::vec3 toPlayer = playerPosition - closestBody->position;
            const float distance = glm::length(toPlayer);

            if (!closestBody->stuck && distance > 0.001f) {
                const glm::vec3 boost = toPlayer / distance * pullSpeed;
                EnemyRuntime* enemy = enemyManager
                                      ? enemyManager->findByBodyId(closestBody->id)
                                      : nullptr;

                if (enemy) {
                    enemy->pullVelocity += boost;
                } else {
                    closestBody->velocity += boost;
                }
            }
        } else if (hitWorld) {
            const glm::vec3 toSurface = worldHit - playerPosition;
            const float distance = glm::length(toSurface);

            if (distance > 0.001f) {
                characterController->applyPullVelocity(toSurface / distance * pullSpeed);
            }
        }
    }

    if (keyBindings["ConvertToFluid"].wasJustReleased && skillTree.GetPage(1).skills[1].level > 0) {
        convertSolidWorldToType(characterController->getPosition(), 60.0f, 3);
    }
    if (keyBindings["ExpandFluid"].wasJustReleased && characterController->getState().isInFluid &&
        skillTree.GetPage(1).skills[4].level > 0) {
        convertEmptyWorldToMaterial(characterController->getPosition(), 90.0f,
                                    sampleMaterialAtWorld(chunkManager.get(), characterController->getPosition()));
        convertEmptyWorldToType(characterController->getPosition(), 90.0f, 3);
    }


if(keyBindings["RollLeft"].wasJustPressed)
{
    RayCastResult hit = rayCastFromCamera(5.0f);
    glm::vec3 spellCenter = hit.hit ? hit.hitPosition :
                            (cameraPos + getCameraFront() * 35.0f);

    waveManager.materialMined+=mineSolidWorld(spellCenter, 12.0f);

    std::cout<<"current material collected: "<<waveManager.materialMined<<"\n";
}


// Character movement - perfect for your controller

// Update camera to follow character
updateCamera();
if(skillTree.GetPage(3).skills[2].level>0&&sampleMaterialAtWorld(chunkManager.get(),characterController->getPosition())==6u)
{
    setPlayerHealth(getPlayerHealth()+2.5f*deltaTime);
}
if(skillTree.GetPage(1).skills[3].level>0)
{
    setPlayerHealth(getPlayerHealth()+5.0f*deltaTime);
}
burn01(1.0f,5.0f);

// Update dynamic chunks
// chunkManager->forEachDynamicChunk([this](Chunk* chunk) {
// Physics, animation, etc.
//});

// Update fluid chunks
//chunkManager->forEachFluidChunk([this](Chunk* chunk) {
// Fluid simulation
//});
    damageTimer+=deltaTime;
    while (damageTimer >= damageTimeframe)
    {
        damageTimer -= damageTimeframe;
        applyPlayerDamage();
    }

}

    void Game::updateAdaptiveChunkBudget(float rawDeltaTime)
    {
        const float frameTimeMs = rawDeltaTime * 1000.0f;
        smoothedFrameTimeMs = glm::mix(smoothedFrameTimeMs, frameTimeMs, 0.1f);

        const float targetFrameMs = 11.1f;
        const float headroomMs = targetFrameMs - smoothedFrameTimeMs;

        int step = 0;
        if (headroomMs > 0.0f) {
            // We have headroom: climb slowly to avoid re-triggering a stall
            step = (int)(headroomMs * 1.0f) + 1;
        } else {
            // We're over budget: back off faster
            step = (int)(headroomMs * 3.0f); // headroomMs is negative here, so step is negative
        }

        currentMaxCalcPerFrame += step;
        currentMaxCalcPerFrame = glm::clamp(currentMaxCalcPerFrame, kMinCalcPerFrame, kMaxCalcPerFrame);

        chunkManager->setMaxCalcPerFrame(currentMaxCalcPerFrame);
    }

    void Game::updateChunkLODs()
    {
        const glm::vec3 camFront = glm::normalize(getCameraFront());

        chunkManager->forEachChunk([this, &camFront](Chunk* chunk) {
            if (chunk->isCleared || !chunk->voxelData) return;
            if (chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT) return;

            if (!shouldKeepChunkResident(chunk->coord.x, chunk->coord.y, chunk->coord.z,camFront, RenderingRange)) {
                return;
            }

            float dist = glm::distance(
                    chunkManager->getChunkMin(chunk->coord) + glm::vec3(CHUNK_SIZE * VOXEL_SIZE * 0.5f),
                    cameraPos
            );

            int lod = 0;
            if (dist > lodDistance3) lod = 3;
            else if (dist > lodDistance2) lod = 2;
            else if (dist > lodDistance1) lod = 1;

            if (chunk->currentLod != lod) {
                chunkManager->markChunkDirty(chunk->coord, true);
            }
        });
    }

glm::vec3 Game::getCameraFront() const {
        return glm::normalize(cameraForward);
    }


bool Game::shouldKeepChunkResident(
            int cx, int cy, int cz,
            const glm::vec3& cameraFront,
            float renderRadius) const
    {
        constexpr float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
        const float chunkRadius = 0.5f * glm::sqrt(3.0f) * chunkWorldSize;

        const glm::vec3 center =
                (glm::vec3((float)cx, (float)cy, (float)cz) + glm::vec3(0.5f))
                * chunkWorldSize;

        const glm::vec3 toCenter = center - cameraPos;
        const float dist = glm::length(toCenter);

        if (dist < 0.0001f) return true;

        // Use the chunk sphere, not just the center
        const glm::vec3 dir = toCenter / dist;

        // Expand the cone slightly by angular size of the sphere
        const float angularMargin = glm::clamp(chunkRadius / dist, 0.0f, 0.5f);

        constexpr float halfConeDegrees = 55.0f;
        const float minDot = glm::cos(glm::radians(halfConeDegrees));

        return glm::dot(cameraFront, dir) >= (minDot - angularMargin);
    }

////----Rendering Code--------------------------------------------------------------------------------------------------------------------------

//------General Rendering-Code------------------------------------------------------------------------------------------------------------------
    void Game::renderSkybox() {
    TRACY_CPU_ZONE("Game::renderSkybox");
    TRACY_GPU_ZONE("Skybox");

    if (!skyboxBaked) {
        bakeNebulaCubemap(512);
        std::cout<<"Baked now\n";
    }
    if (!skyboxRuntimeShader)
    {
        std::cout<<"No skybox shader found\n";
        return;
    }

    GLint oldDepthFunc;
    glGetIntegerv(GL_DEPTH_FUNC, &oldDepthFunc);
    GLboolean depthMask;
    glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);

    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_FALSE);

    skyboxRuntimeShader->use();
    skyboxRuntimeShader->setFloat("uBrightness",settings.brightness);
    skyboxRuntimeShader->setFloat("uGamma",settings.gamma);
    skyboxRuntimeShader->setFloat("time", (float)glfwGetTime());

    float aspect = (float)windowWidth / (float)windowHeight;
    glm::mat4 projection;
    if(characterController)
    {
        glm::vec3 velocity = characterController->getVelocity();
        float speed = glm::sqrt(velocity.x*velocity.x+velocity.y*velocity.y+velocity.z*velocity.z);
        projection = glm::perspective(glm::radians((45.0f*(1+(smoothedFovSpeed/(characterController->settings.terminalVelocity/4))))*settings.fov), aspect, nearPlane, farPlane);
    } else
    {
        projection = glm::perspective(glm::radians(45.0f*settings.fov), aspect, nearPlane, farPlane);
    }
    glm::vec3 camUp = getCameraUp();
    glm::mat4 view = glm::lookAt(cameraPos, cameraPos + getCameraFront(), camUp);
    skyboxRuntimeShader->setMatrix("projection", projection);
    skyboxRuntimeShader->setMatrix("view", view);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_CUBE_MAP, nebulaCubemap);
    skyboxRuntimeShader->setInt("nebulaCube", 0);

    glBindVertexArray(skyboxVAO);
    glDrawArrays(GL_TRIANGLES, 0, 36);
    glBindVertexArray(0);

    if (skyboxVAO == 0 || nebulaCubemap == 0) {
        std::cerr << "Skybox resources are not initialized: VAO="
        << skyboxVAO << ", cubemap=" << nebulaCubemap << '\n';
        return;

    }

    glDepthFunc(oldDepthFunc);
    glDepthMask(depthMask);
    }

    void Game::renderChunks()
    {
        TRACY_CPU_ZONE("Game::renderChunks");
        TRACY_GPU_ZONE("Chunks (total)");

        int built = 0;
        int lighted = 0;

        glPolygonMode(GL_FRONT_AND_BACK, DebugMode2 ? GL_LINE : GL_FILL);

        float aspect = (windowHeight == 0) ? (float)windowWidth : (float)windowWidth / (float)windowHeight;
        glm::vec3 velocity = characterController->getVelocity();
        float speed = glm::sqrt(velocity.x*velocity.x+velocity.y*velocity.y+velocity.z*velocity.z);
        glm::mat4 projection = glm::perspective(glm::radians((45.0f*(1+(smoothedFovSpeed/(characterController->settings.terminalVelocity/4))))*settings.fov), aspect, nearPlane, farPlane);
        glm::vec3 camUp = getCameraUp();
        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + getCameraFront(), camUp);
        glm::mat4 pv = projection * view;

        frameCounter++;
        chunkRenderer->frameCounter += 1;

        // Cleanup distant chunks periodically (every 60 frames)
        if (chunkMaintenanceElapsed >= 1.0f) {
            chunkMaintenanceElapsed = 0.0f;
            TRACY_CPU_ZONE("renderChunks::cleanupDistantSlots");
            chunkManager->cleanupDistantChunks(cameraPos, cameraForward, RenderingRange);
            const glm::vec3 camFront = glm::normalize(getCameraFront());
            updateChunkLODs();
        }

        visibleSlots.clear();
        visibleFluidSlots.clear();
        chunkRenderer->resolvePendingVertexCounts();
        chunkRenderer->resolvePendingFluidVertexCounts();

        // Generate meshes / rebuild emissive lights
        {
            TRACY_CPU_ZONE("renderChunks::PrepareMeshesAndLights");

            auto visibleChunks = chunkManager->getVisibleChunks(
                    pv,
                    cameraPos,
                    RenderingRange * CHUNK_SIZE * VOXEL_SIZE
            );

            for (const auto& info : visibleChunks) {
                Chunk* chunk = info.chunk;
                if (!chunk || chunk->isCleared) continue;

                if (chunk->meshDirty && !chunk->queuedForRebuild) {
                    chunkManager->markChunkDirty(info.coord, chunk->lodOnlyDirty);
                }

                if (!chunk->gpuCache.isValid ||
                    chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT) {
                    chunk->meshDirty = true;
                    chunkManager->markChunkDirty(info.coord);
                    continue;
                }

                chunk->terrainFade = glm::clamp(
                        chunk->terrainFade + glm::max(deltaTime, 0.0f) / 0.4f,
                        0.0f,
                        1.0f
                );
                visibleSlots.push_back(chunk);

                if (chunk->hasFluid) {
                    visibleFluidSlots.push_back(chunk->gpuSlot);
                }
            }
        }

        // Draw solid chunks
        {
            TRACY_CPU_ZONE("renderChunks::DrawBatched");
            TRACY_GPU_ZONE("Chunks::DrawBatched");

            glDisable(GL_BLEND);
            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);

            voxelShader->use();
            voxelShader->setFloat("uBrightness",settings.brightness);
            voxelShader->setFloat("uGamma",settings.gamma);


            const int previewSlot = heldSpellSlot();

            if (previewSlot >= 0) {
                const auto preview = resolvePlayerSpell(
                        static_cast<std::size_t>(previewSlot)
                );

                voxelShader->setInt("uOverlayEnabled", 1);
                voxelShader->setVec3(
                        "uOverlayCenter",
                        preview.formation.center
                );
                voxelShader->setFloat(
                        "uOverlayRadius",
                        preview.searchRadius
                );
                voxelShader->setVec3(
                        "uOverlayColor",
                        glm::vec3(0.25f, 1.0f, 0.35f)
                );
                voxelShader->setFloat("uOverlayAlpha", 0.25f);
            } else {
                voxelShader->setInt("uOverlayEnabled", 0);
            }

            voxelShader->setFloat("scale", 1.0f);

            voxelShader->setInt("uNormalYFlip", 0);
            voxelShader->setFloat("uNormalStrength", 1.0f);
            voxelShader->setFloat("uHeightScale", 1.0f);
            voxelShader->setFloat("uAOStrength", 0.5f);

            voxelShader->setMatrix("model", glm::mat4(1.0f));
            voxelShader->setMatrix("mvp", pv);

            voxelShader->setVec3("viewPos", cameraPos);
            voxelShader->setVec3("ambientColor", glm::vec3(0.85f));

            voxelShader->setBool("uHasPlayerContact", characterController->hasWorldContact());
            voxelShader->setVec3("uPlayerContactPoint", characterController->getCurrentContactPoint());

            std::array<uint32_t, 20> excludedMaterials{};
            uint32_t excludedCount = 0;

            if (previewSlot >= 0) {
                const auto& materials =
                        spellcraftLoadout[previewSlot].materials;

                for (std::size_t i = 0; i < materials.size(); ++i) {
                    if (!materials[i]) {
                        excludedMaterials[excludedCount++] =
                                static_cast<uint32_t>(i);

                        excludedMaterials[excludedCount++] =
                                static_cast<uint32_t>(i + 10);
                    }
                }
            }

            voxelShader->setUInt(
                    "uExcludedMaterialCount",
                    excludedCount
            );

            if (excludedCount > 0) {
                voxelShader->setUIntArray(
                        "uExcludedMaterials",
                        excludedMaterials.data(),
                        excludedCount
                );
            }
            //voxelShader->setUInt("uTargetType", 1u);

            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D_ARRAY, materialAlbedoArrayTexId);
            voxelShader->setInt("uAlbedoArray", 0);

            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D_ARRAY, materialNormalArrayTexId);
            voxelShader->setInt("uNormalArray", 1);

            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_2D_ARRAY, materialRoughArrayTexId);
            voxelShader->setInt("uRoughArray", 2);

            glActiveTexture(GL_TEXTURE3);
            glBindTexture(GL_TEXTURE_2D_ARRAY, materialAOArrayTexId);
            voxelShader->setInt("uAOArray", 3);

            glActiveTexture(GL_TEXTURE4);
            glBindTexture(GL_TEXTURE_2D_ARRAY, materialHeightArrayTexId);
            voxelShader->setInt("uHeightArray", 4);

            voxelShader->setFloatArray("uMatRoughness", rough.data(), 64);
            voxelShader->setFloatArray("uMatSpecular", spec.data(), 64);
            voxelShader->setFloatArray("uUVScale", uvScale.data(), 64);
            static float frameTime = 0.0f;
            frameTime += deltaTime;
            voxelShader->setFloat("uTime", frameTime / 1.5f);

            if (DebugMode1) voxelShader->setInt("debugMode", activeDebugMode % 7);

            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, chunkRenderer->ssboLights);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, chunkRenderer->ssboChunkLightIdx);

            glBindVertexArray(chunkRenderer->globalChunkVAO);
            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, chunkRenderer->chunkIndirectBuffer);

            const GLuint program = voxelShader->getProgramID();
            const GLint visibilityLocation = glGetUniformLocation(program, "uTerrainVisibility");
            const GLint lodModeLocation = glGetUniformLocation(program, "uLodMode");
            const GLint lodFadeLocation = glGetUniformLocation(program, "uLodFade");

            voxelShader->setBool("uTerrainFadeEnabled", true);

            glUniform1f(
                    glGetUniformLocation(program, "uTerrainFadeStart"),
                    farPlane - 5.0f * chunkDist
            );
            glUniform1f(
                    glGetUniformLocation(program, "uTerrainFadeEnd"),
                    farPlane - chunkDist
            );

            for (const Chunk* chunk : visibleSlots) {
                glUniform1f(visibilityLocation, chunk->terrainFade);

                const bool fading =
                        !DebugMode1 &&
                        chunk->lodSnapshotSlot != UINT32_MAX &&
                        !(chunk->meshDirty && !chunk->lodOnlyDirty);

                glUniform1f(lodFadeLocation, chunk->lodFade);

                if (fading) {
                    glUniform1i(lodModeLocation, 1);

                    const GLsizeiptr oldOffset =
                            static_cast<GLsizeiptr>(chunk->lodSnapshotSlot) *
                            sizeof(DrawArraysIndirectCommand);

                    glDrawArraysIndirect(
                            GL_TRIANGLES,
                            reinterpret_cast<const void*>(oldOffset)
                    );
                }

                glUniform1i(lodModeLocation, fading ? 2 : 0);

                const GLsizeiptr offset =
                        static_cast<GLsizeiptr>(chunk->gpuSlot) *
                        sizeof(DrawArraysIndirectCommand);

                glDrawArraysIndirect(GL_TRIANGLES, reinterpret_cast<const void*>(offset));
            }

            glUniform1i(lodModeLocation, 0);
            voxelShader->setBool("uTerrainFadeEnabled", false);

            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
            glBindVertexArray(0);
        }

        std::vector<SunInstance> billboardRenderList = emissiveBillboards;
        appendSpellBillboards(billboardRenderList);

        if (!billboardRenderList.empty() && !DebugMode1) {
            sunBillboards.render(
                    billboardRenderList,
                    view,
                    projection,
                    static_cast<float>(glfwGetTime()),
                    settings.gamma,
                    settings.brightness,
                    cameraPos,
                    farPlane - 5.0f * chunkDist,
                    farPlane - chunkDist
            );        }
    }

    void Game::renderAnimatedVoxels() {
        TRACY_CPU_ZONE("Game::renderAnimatedVoxels");
        TRACY_GPU_ZONE("AnimatedVoxels");

        struct Instance {
            glm::vec4 posSize;         // xyz centre, w edge length
            glm::vec4 colorMaterial;   // rgb spell colour, a spell material
            glm::vec2 slotOpacity;     // chunk light slot, opacity
        };
        static std::vector<Instance> instances;   // keeps its memory between frames
        instances.clear();

        // Cubes take the lights of the chunk they end up in, like the real voxels
        const float chunkWorld = CHUNK_SIZE * VOXEL_SIZE;
        glm::ivec3 cachedCoord(INT32_MAX);
        float cachedSlot = 0.0f;

        for (const auto &v : spellSystem->animated()) {
            const bool fading = !v.isAnimating && !v.hasArrived;
            if (fading && v.fade <= 0.0f) continue;

            const glm::ivec3 coord(glm::floor(v.targetPos / chunkWorld));
            if (coord != cachedCoord) {
                cachedCoord = coord;
                const auto* chunk = chunkManager->getChunk(ChunkCoord{coord.x, coord.y, coord.z});
                cachedSlot = chunk && chunk->gpuSlot != FixedGridChunkManager::INVALID_GPU_SLOT
                             ? static_cast<float>(chunk->gpuSlot) : 0.0f;
            }

            // full size once in place, shrinking slightly while it dissolves
            const float edge = v.size * (v.isAnimating ? 0.65f : fading ? 0.85f + 0.15f * v.fade : 1.0f);
            instances.push_back({glm::vec4(v.currentPos, edge),
                                 glm::vec4(v.color, static_cast<float>(v.material)),
                                 glm::vec2(cachedSlot, fading ? v.fade : 1.0f)});
        }
        if (instances.empty()) return;

        static Shader shader(resolveAssetPath("shaders/voxel_anim.vert"),
                             resolveAssetPath("shaders/voxel_anim.frag"));
        static GLuint vao = 0, cubeVBO = 0, cubeEBO = 0, instanceVBO = 0;
        if (vao == 0) {
            const float vertices[] = {
                    -0.5f, -0.5f,  0.5f,   0.5f, -0.5f,  0.5f,   0.5f,  0.5f,  0.5f,   -0.5f,  0.5f,  0.5f,
                    -0.5f, -0.5f, -0.5f,   0.5f, -0.5f, -0.5f,   0.5f,  0.5f, -0.5f,   -0.5f,  0.5f, -0.5f
            };
            const unsigned int indices[] = {
                    0,1,2, 2,3,0,   4,5,6, 6,7,4,   4,0,3, 3,7,4,
                    1,5,6, 6,2,1,   3,2,6, 6,7,3,   4,5,1, 1,0,4
            };

            glGenVertexArrays(1, &vao);
            glBindVertexArray(vao);

            glGenBuffers(1, &cubeVBO);
            glBindBuffer(GL_ARRAY_BUFFER, cubeVBO);
            glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);

            glGenBuffers(1, &cubeEBO);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, cubeEBO);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);

            glGenBuffers(1, &instanceVBO);
            glBindBuffer(GL_ARRAY_BUFFER, instanceVBO);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Instance), nullptr);
            glVertexAttribDivisor(1, 1);
            glEnableVertexAttribArray(2);
            glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(Instance),
                                  reinterpret_cast<void*>(sizeof(glm::vec4)));
            glVertexAttribDivisor(2, 1);
            glEnableVertexAttribArray(3);
            glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, sizeof(Instance),
                                  reinterpret_cast<void*>(2 * sizeof(glm::vec4)));
            glVertexAttribDivisor(3, 1);

            glBindVertexArray(0);
        }

        glBindBuffer(GL_ARRAY_BUFFER, instanceVBO);
        glBufferData(GL_ARRAY_BUFFER, instances.size() * sizeof(Instance), instances.data(), GL_STREAM_DRAW);
        glBindBuffer(GL_ARRAY_BUFFER, 0);

        const float aspect = windowHeight == 0 ? (float) windowWidth : (float) windowWidth / (float) windowHeight;
        const float fov = 45.0f * (1.0f + smoothedFovSpeed /
                                          (characterController->settings.terminalVelocity / 4.0f)) * settings.fov;
        const glm::mat4 pv = glm::perspective(glm::radians(fov), aspect, nearPlane, farPlane) *
                             glm::lookAt(cameraPos, cameraPos + getCameraFront(), getCameraUp());

        shader.use();
        shader.setMatrix("pv", pv);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialAlbedoArrayTexId);
        shader.setInt("uAlbedoArray", 0);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialAOArrayTexId);
        shader.setInt("uAOArray", 1);
        glActiveTexture(GL_TEXTURE0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, chunkRenderer->ssboLights);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, chunkRenderer->ssboChunkLightIdx);
        shader.setVec3("viewPos", cameraPos);
        shader.setFloatArray("uUVScale", uvScale.data(), 64);
        shader.setFloat("uGamma", settings.gamma);
        shader.setFloat("uBrightness", settings.brightness);

        glEnable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);   // the cubes are opaque
        glBindVertexArray(vao);
        glDrawElementsInstanced(GL_TRIANGLES, 36, GL_UNSIGNED_INT, nullptr,
                                static_cast<GLsizei>(instances.size()));
        glBindVertexArray(0);
    }

    void Game::renderPhysicsFormations() {
        TRACY_CPU_ZONE("Game::renderPhysicsFormations");
        TRACY_GPU_ZONE("PhysicsFormations");
        if (spellSystem->spells().empty()) return;


        voxelShader->use();
        voxelShader->setFloat("uBrightness",settings.brightness);
        voxelShader->setFloat("uGamma",settings.gamma);
        float aspect = (windowHeight == 0) ? (float) windowWidth / 1.0f : (float) windowWidth / (float) windowHeight;
        glm::vec3 velocity = characterController->getVelocity();
        float speed = glm::sqrt(velocity.x*velocity.x+velocity.y*velocity.y+velocity.z*velocity.z);
        glm::mat4 projection = glm::perspective(glm::radians((45.0f*(1+(smoothedFovSpeed/(characterController->settings.terminalVelocity/4))))*settings.fov), aspect, nearPlane, farPlane);
        glm::vec3 camUp = getCameraUp();
        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + getCameraFront(), camUp);
        glm::mat4 pv = projection * view;

        voxelShader->setVec3("viewPos", cameraPos);
        voxelShader->setVec3("ambientColor", glm::vec3(0.85f));

        voxelShader->setFloat("scale", 1.0f);

        glDisable(GL_BLEND);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialAlbedoArrayTexId);
        voxelShader->setInt("uAlbedoArray", 0);


        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialNormalArrayTexId);
        voxelShader->setInt("uNormalArray", 1);

        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialRoughArrayTexId);
        voxelShader->setInt("uRoughArray", 2);

        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialAOArrayTexId);
        voxelShader->setInt("uAOArray", 3);

        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialHeightArrayTexId);
        voxelShader->setInt("uHeightArray", 4);

        voxelShader->setFloatArray("uMatRoughness", rough.data(), 64);
        voxelShader->setFloatArray("uMatSpecular",  spec.data(), 64);
        voxelShader->setFloatArray("uUVScale",      uvScale.data(), 64);

        voxelShader->setFloat("uNormalYFlip", 0.0f);
        voxelShader->setFloat("uNormalStrength", 1.0f);
        voxelShader->setFloat("uHeightScale", 1.0f);
        voxelShader->setFloat("uAOStrength", 1.0f);

        voxelShader->setInt("uBurnEnabled", 0);
        voxelShader->setFloat("uBurn", 0.0f);
        voxelShader->setVec3("uBurnCenter", glm::vec3(0.0f));
        voxelShader->setFloat("uBurnRadius", 0.0f);
        voxelShader->setFloat("uBurnNoiseScale", 0.35f);
        voxelShader->setFloat("uBurnEdgeWidth", 0.12f);
        voxelShader->setVec3("uBurnEmberColor", glm::vec3(2.5f, 0.9f, 0.2f));
        voxelShader->setFloat("uBurnCharStrength", 0.85f);
        static float frameTime = 0.0f;
        frameTime += deltaTime;
        voxelShader->setFloat("uTime", frameTime);

        const GLint heatLocation =
                glGetUniformLocation(voxelShader->getProgramID(), "uSpellHeat");
        const GLint velocityLocation =
                glGetUniformLocation(voxelShader->getProgramID(), "uSpellVelocityDir");
        const GLint radiusLocation =
                glGetUniformLocation(voxelShader->getProgramID(), "uSpellHeatRadius");

        for (const auto& spell : spellSystem->spells()) {
            if (!spell.isPhysicsEnabled || spell.physicsBodyId == 0) {
                continue;
            }

            VoxelPhysicsBody* body =
                    voxelPhysics->getBodyById(spell.physicsBodyId);

            if (body == nullptr || !body->active || body->fluid || body->renderMesh == nullptr) {
                continue;
            }

            const PhysicsMeshData& mesh = *body->renderMesh;

            if (!mesh.isValid || mesh.vertexCount <= 0) {
                continue;
            }

            glm::mat4 model = glm::translate(
                    glm::mat4(1.0f),
                    body->position);

            model *= glm::mat4_cast(body->orientation);

            voxelShader->setMatrix("model", model);
            voxelShader->setMatrix("mvp", pv * model);

            if (spell.burn.active) {
                const float u = burn01(spell.burn.t, spell.burn.duration);

                voxelShader->setInt("uBurnEnabled", 1);
                voxelShader->setFloat("uBurn", u);
                voxelShader->setVec3("uBurnCenter", spell.burn.center);
                voxelShader->setFloat("uBurnRadius", spell.burn.radius);
                voxelShader->setFloat("uBurnNoiseScale", spell.burn.noiseScale);
                voxelShader->setFloat("uBurnEdgeWidth", spell.burn.edgeWidth);
                voxelShader->setVec3(
                        "uBurnEmberColor",
                        glm::vec3(2.5f, 0.9f, 0.2f));
                voxelShader->setFloat("uBurnCharStrength", 0.85f);
            } else {
                voxelShader->setInt("uBurnEnabled", 0);
            }

            const float spellSpeed = glm::length(body->velocity);
            const float heat = glm::smoothstep(
                    20.0f * VOXEL_SIZE,
                    160.0f * VOXEL_SIZE,
                    spellSpeed
            );

            const glm::vec3 direction = spellSpeed > 0.0001f
                                        ? body->velocity / spellSpeed
                                        : glm::vec3(0.0f, 0.0f, 1.0f);

            glUniform1f(heatLocation, heat);
            glUniform3f(velocityLocation, direction.x, direction.y, direction.z);
            glUniform1f(radiusLocation, glm::max(body->radius, VOXEL_SIZE));

            glBindVertexArray(mesh.vao);
            glDrawArrays(GL_TRIANGLES, 0, mesh.vertexCount);
            glBindVertexArray(0);
        }

        glUniform1f(heatLocation, 0.0f);
    }



    void Game::renderEnemies() {
        if (!enemyManager) return;

        voxelShader->use();
        voxelShader->setFloat("uBrightness",settings.brightness);
        voxelShader->setFloat("uGamma",settings.gamma);

        float aspect = (windowHeight == 0) ? (float)windowWidth : (float)windowWidth / (float)windowHeight;
        glm::vec3 velocity = characterController->getVelocity();
        float speed = glm::sqrt(velocity.x*velocity.x+velocity.y*velocity.y+velocity.z*velocity.z);
        glm::mat4 projection = glm::perspective(glm::radians((45.0f*(1+(smoothedFovSpeed/(characterController->settings.terminalVelocity/4))))*settings.fov), aspect, nearPlane, farPlane);
        glm::vec3 camUp = getCameraUp();
        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + getCameraFront(), camUp);
        glm::mat4 pv = projection * view;

        voxelShader->setVec3("viewPos", cameraPos);
        voxelShader->setVec3("ambientColor", glm::vec3(0.85f));

        glDisable(GL_BLEND);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialAlbedoArrayTexId);
        voxelShader->setInt("uAlbedoArray", 0);


        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialNormalArrayTexId);
        voxelShader->setInt("uNormalArray", 1);

        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialRoughArrayTexId);
        voxelShader->setInt("uRoughArray", 2);

        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialAOArrayTexId);
        voxelShader->setInt("uAOArray", 3);

        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialHeightArrayTexId);
        voxelShader->setInt("uHeightArray", 4);

        voxelShader->setFloatArray("uMatRoughness", rough.data(), 64);
        voxelShader->setFloatArray("uMatSpecular",  spec.data(), 64);
        voxelShader->setFloatArray("uUVScale",      uvScale.data(), 64);

        voxelShader->setFloat("uNormalYFlip", 0.0f);
        voxelShader->setFloat("uNormalStrength", 1.0f);
        voxelShader->setFloat("uHeightScale", 1.0f);
        voxelShader->setFloat("uAOStrength", 1.0f);

        for (auto& e : enemyManager->all()) {
            if (e.renderParts.empty()) continue;

            glm::vec3 volumeCenterLocal = glm::vec3(16.0f, 16.0f, 16.0f) * VOXEL_SIZE;

            glm::mat4 model = glm::translate(glm::mat4(1.0f), e.inst.position);

            if (e.inst.rotation != glm::quat(1,0,0,0)) {
                model *= glm::mat4_cast(e.inst.rotation);
            }

            model = glm::translate(model, -volumeCenterLocal);

            voxelShader->setMatrix("model", model);
            voxelShader->setMatrix("mvp", pv * model);
            voxelShader->setFloat("emission", 0.3f);
            voxelShader->setVec3("emissionColor", glm::vec3(0.4,0.0,0.4));

            voxelShader->setFloat("scale", e.inst.body ? e.inst.body->radius : e.inst.currentRadius);
            glm::vec3 eyeCenterLocal = glm::vec3(16.0f, 16.0f, 16.0f) * VOXEL_SIZE
                                       + glm::vec3(e.inst.currentRadius * 0.65f, 0.0f, 0.0f);
            voxelShader->setVec3("uEyeCenterLocal", eyeCenterLocal / e.inst.currentRadius);
            voxelShader->setVec3("uEyeForwardLocal", glm::vec3(1.0f, 0.0f, 0.0f));
            voxelShader->setFloat("uTime", (float)glfwGetTime());

            for (auto& part : e.renderParts) {
                if (!part.mesh.isValid || part.mesh.vertexCount == 0) continue;

                glBindVertexArray(part.mesh.vao);
                glDrawArrays(GL_TRIANGLES, 0, (GLsizei)part.mesh.vertexCount);
            }

            glBindVertexArray(0);
        }
    }

    ResolvedSpellDefinition Game::resolvePlayerSpell(std::size_t slot) {
        const glm::vec3 direction = getCameraFront();

        float sizeMultiplier = 1.0f;
        float rangeMultiplier = 1.0f;

        const auto environment = characterController->getEnvironmentMaterial();

        if (environment.valid && environment.id == 6u) {
            if (environment.fluid) {
                rangeMultiplier = 1.5f;
            } else {
                sizeMultiplier = 1.5f;
            }

            if (skillTree.GetPage(3).skills[1].level > 0) {
                sizeMultiplier *= 2.0f;
                rangeMultiplier *= 2.0f;
            }

            if (skillTree.GetPage(3).skills[9].level > 0) {
                sizeMultiplier *= 3.0f;
                rangeMultiplier *= 3.0f;
            }
        }

        const auto& definition = spellcraftLoadout.at(slot);
        const glm::vec3 playerPosition = characterController->getPosition();

        const auto freeTarget = [&]() {
            const float maxDistance = 5.0f * rangeMultiplier;
            const float step = VOXEL_SIZE * 0.25f;

            if (sampleDensityAtWorld(cameraPos) >= 0.0f) {
                return cameraPos;
            }

            float previous = 0.0f;

            while (previous < maxDistance) {
                const float distance = std::min(previous + step, maxDistance);

                if (sampleDensityAtWorld(cameraPos + direction * distance) >= 0.0f) {
                    float low = previous;
                    float high = distance;

                    for (int i = 0; i < 8; ++i) {
                        const float mid = (low + high) * 0.5f;

                        if (sampleDensityAtWorld(cameraPos + direction * mid) >= 0.0f) {
                            high = mid;
                        } else {
                            low = mid;
                        }
                    }

                    return cameraPos + direction * high;
                }

                previous = distance;
            }

            return cameraPos + direction * 35.0f * rangeMultiplier;
        };

        glm::vec3 center(0.0f);
        uint64_t targetEnemyId = 0;

        switch (definition.targeting) {
            case TargetingType::PlayerPosition:
                center = playerPosition;
                break;

            case TargetingType::FixedDistance:
                center = playerPosition +
                         direction *
                         std::clamp(definition.targetDistance, 5.0f, 200.0f) *
                         rangeMultiplier;
                break;

            case TargetingType::EnemyPosition: {
                center = freeTarget();
                float closestDistance = 1000.0f * rangeMultiplier;

                if (enemyManager && voxelPhysics) {
                    for (const auto& enemy : enemyManager->all()) {
                        if (enemy.inst.hp <= 0.0f ||
                            enemy.inst.pendingRemoval ||
                            enemy.inst.bodyId == 0) {
                            continue;
                        }

                        const auto* body =
                                voxelPhysics->getBodyById(enemy.inst.bodyId);

                        if (!body || !body->active) continue;

                        const glm::vec3 delta = body->position - cameraPos;
                        const float distance = glm::length(delta);

                        if (distance < 0.001f ||
                            distance >= closestDistance ||
                            glm::dot(delta / distance, direction) < 0.8660254f) {
                            continue;
                        }

                        const glm::vec3 ray = delta / distance;
                        bool visible = true;

                        for (float t = VOXEL_SIZE;
                             t < distance - body->radius;
                             t += VOXEL_SIZE * 0.5f) {
                            if (sampleDensityAtWorld(cameraPos + ray * t) >= 0.0f) {
                                visible = false;
                                break;
                            }
                        }

                        if (!visible) continue;

                        closestDistance = distance;
                        center = body->position;
                        targetEnemyId = body->id;
                    }
                }

                break;
            }

            case TargetingType::SnapToSurface: {
                center = freeTarget();

                const glm::vec3 origin = center;
                const bool startsInside =
                        sampleDensityAtWorld(origin) >= 0.0f;

                const float step = VOXEL_SIZE * 0.5f;
                const float maxDistance = VOXEL_SIZE * 4.0f;
                float bestDistance = maxDistance + step;

                for (int x = -1; x <= 1; ++x) {
                    for (int y = -1; y <= 1; ++y) {
                        for (int z = -1; z <= 1; ++z) {
                            if (x == 0 && y == 0 && z == 0) continue;

                            const glm::vec3 ray =
                                    glm::normalize(glm::vec3(x, y, z));

                            float previous = 0.0f;

                            for (float distance = step;
                                 distance <= maxDistance &&
                                 previous < bestDistance;
                                 distance += step) {
                                const bool inside =
                                        sampleDensityAtWorld(
                                                origin + ray * distance) >= 0.0f;

                                if (inside != startsInside) {
                                    float low = previous;
                                    float high = distance;

                                    for (int i = 0; i < 8; ++i) {
                                        const float mid = (low + high) * 0.5f;

                                        const bool middleInside =
                                                sampleDensityAtWorld(
                                                        origin + ray * mid) >= 0.0f;

                                        if (middleInside == startsInside) {
                                            low = mid;
                                        } else {
                                            high = mid;
                                        }
                                    }

                                    if (high < bestDistance) {
                                        bestDistance = high;
                                        center = origin + ray * high;
                                    }

                                    break;
                                }

                                previous = distance;
                            }
                        }
                    }
                }

                break;
            }

            case TargetingType::FreeTargeting:
                center = freeTarget();
                break;
        }

        auto result = resolveSpellDefinition(
                definition,
                center,
                direction,
                characterController->getUpDirection(),
                sizeMultiplier);

        if (result.formation.type != FormationType::SPEAR) {   // spear applies it above, with its cap
            result.formation.radius *= sizeMultiplier;
            result.formation.sizeX *= sizeMultiplier;
            result.formation.sizeY *= sizeMultiplier;
            result.formation.sizeZ *= sizeMultiplier;
        }

        result.orbitFollowsPlayer =
                result.orbitEnabled &&
                definition.targeting == TargetingType::PlayerPosition;

        result.orbitEnemyBodyId =
                result.orbitEnabled ? targetEnemyId : 0;

        // Thrown spear: put the tip on the aim point, not the middle of the shaft
        if (result.formation.type == FormationType::SPEAR && result.launchSpeed > 0.0f && !result.radial &&
            definition.targeting == TargetingType::FreeTargeting) {
            const float half = result.formation.sizeZ * 0.5f;
            const float aim = glm::dot(result.formation.center - cameraPos, direction);
            result.formation.center = cameraPos + direction * std::max(aim - half, half + 2.0f * VOXEL_SIZE);
        }

        result.patternOrigin = playerPosition;
        positionOrbitFormation(result, direction, characterController->getUpDirection());

        return result;
    }

    int Game::heldSpellSlot() {
        const char* names[] = {
                "CastSlot1",
                "CastSlot2",
                "CastSlot3"
        };

        for (int i = 0; i < 3; ++i) {
            if (keyBindings[names[i]].isHeld) return i;
        }

        return -1;
    }

    void Game::renderSpellPreview() {
        TRACY_CPU_ZONE("Game::renderSpellPreview");
        TRACY_GPU_ZONE("SpellPreview");

        if (!spellPreviewShader) return;

        const int slot = heldSpellSlot();
        if (slot < 0) return;

        // Same shots and directions that casting will use
        const auto resolved = resolvePlayerSpell(static_cast<std::size_t>(slot));
        std::vector<FormationParams> formations;
        for (const SpellShot& shot : spellShots(resolved, getCameraFront())) {
            if (shot.delay > 0.0f) continue;
            FormationParams f = shot.formation;
            if (f.type == FormationType::SPEAR && resolved.launchSpeed > 0.0f)
                f.normal = glm::normalize(shot.direction);
            formations.push_back(f);
        }

        const float aspect = windowHeight == 0
                             ? static_cast<float>(windowWidth)
                             : static_cast<float>(windowWidth) /
                               static_cast<float>(windowHeight);

        const float fov = 45.0f *
                          (1.0f + smoothedFovSpeed /
                                  (characterController->settings.terminalVelocity / 4)) *
                          settings.fov;

        const glm::mat4 projection = glm::perspective(
                glm::radians(fov),
                aspect,
                nearPlane,
                farPlane
        );

        const glm::mat4 view = glm::lookAt(
                cameraPos,
                cameraPos + getCameraFront(),
                characterController->getUpDirection()
        );

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);

        spellPreviewShader->use();

        spellPreviewShader->setFloat("uFillRatio", 0.5f);

        spellPreviewShader->setVec3(
                "uLowColor",
                glm::vec3(0.4f, 0.75f, 1.0f)
        );

        spellPreviewShader->setVec3(
                "uHighColor",
                glm::vec3(0.4f, 0.75f, 1.0f)
        );

        spellPreviewShader->setMatrix("pv", projection * view);
        spellPreviewShader->setFloat("uFormationAlpha", 0.35f);

        for (const FormationParams& formation : formations) {
            if (formation.type == FormationType::SPHERE || formation.type == FormationType::HOLLOW_SPHERE) {
                spellPreviewShader->setInt("uPreviewMode", 0);

                glm::mat4 model(1.0f);
                model = glm::translate(model, formation.center);
                model = glm::scale(model, glm::vec3(formation.radius));

                spellPreviewShader->setMatrix("model", model);

                glBindVertexArray(previewSphereVAO);
                glDrawElements(GL_TRIANGLES, previewSphereIndexCount, GL_UNSIGNED_INT, 0);
                glBindVertexArray(0);

                if (formation.type == FormationType::HOLLOW_SPHERE) {
                    glm::mat4 innerModel(1.0f);
                    innerModel = glm::translate(innerModel, formation.center);
                    innerModel = glm::scale(innerModel, glm::vec3(formation.radius * formation.innerRatio));
                    spellPreviewShader->setMatrix("model", innerModel);
                    glBindVertexArray(previewSphereVAO);
                    glDrawElements(GL_TRIANGLES, previewSphereIndexCount, GL_UNSIGNED_INT, 0);
                    glBindVertexArray(0);
                }
            } else if (formation.type == FormationType::CYLINDER) {
                spellPreviewShader->setInt("uPreviewMode", 2);

                glm::mat4 model =
                        glm::translate(glm::mat4(1.0f), formation.center);

                model = glm::scale(
                        model,
                        glm::vec3(
                                formation.radius,
                                formation.sizeY,
                                formation.radius
                        )
                );

                spellPreviewShader->setMatrix("model", model);

                glBindVertexArray(previewCylinderVAO);
                glDrawArrays(
                        GL_TRIANGLES,
                        0,
                        previewCylinderVertexCount
                );
                glBindVertexArray(0);
            } else if (formation.type == FormationType::SPEAR) {
                static GLuint spearProgram = 0;
                if (!spearProgram) {
                    const char* vs = R"(#version 330 core
                        layout(location = 0) in vec3 aPos;
                        layout(location = 1) in vec3 aNormal;
                        uniform mat4 mvp;
                        out vec3 normal;
                        void main() { normal = aNormal; gl_Position = mvp * vec4(aPos, 1.0); })";
                    const char* fs = R"(#version 330 core
                        in vec3 normal;
                        uniform vec4 color;
                        out vec4 fragColor;
                        void main() {
                            float light = 0.6 + 0.4 * abs(dot(normalize(normal), normalize(vec3(0.4, 0.8, 0.45))));
                            fragColor = vec4(color.rgb * light, color.a);
                        })";
                    const auto compile = [](GLenum type, const char* source) {
                        const GLuint shader = glCreateShader(type);
                        glShaderSource(shader, 1, &source, nullptr);
                        glCompileShader(shader);
                        GLint ok = 0;
                        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
                        if (!ok) std::cerr << "Spear preview shader failed to compile\n";
                        return shader;
                    };
                    const GLuint v = compile(GL_VERTEX_SHADER, vs);
                    const GLuint f = compile(GL_FRAGMENT_SHADER, fs);
                    spearProgram = glCreateProgram();
                    glAttachShader(spearProgram, v);
                    glAttachShader(spearProgram, f);
                    glLinkProgram(spearProgram);
                    glDeleteShader(v);
                    glDeleteShader(f);
                }

                static GLuint spearVAO = 0, spearVBO = 0;
                static GLsizei spearVertexCount = 0;
                if (!spearVAO) {
                    const auto data = SpearGeometry::previewTriangles(); // position, normal
                    spearVertexCount = static_cast<GLsizei>(data.size() / 2);
                    glGenVertexArrays(1, &spearVAO);
                    glGenBuffers(1, &spearVBO);
                    glBindVertexArray(spearVAO);
                    glBindBuffer(GL_ARRAY_BUFFER, spearVBO);
                    glBufferData(GL_ARRAY_BUFFER, data.size() * sizeof(glm::vec3), data.data(), GL_STATIC_DRAW);
                    glEnableVertexAttribArray(0);
                    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 2 * sizeof(glm::vec3), nullptr);
                    glEnableVertexAttribArray(1);
                    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 2 * sizeof(glm::vec3),
                                          reinterpret_cast<void*>(sizeof(glm::vec3)));
                }

                const glm::vec3 axis = glm::normalize(formation.normal);
                glm::vec3 u, v;
                SpearGeometry::basis(axis, u, v);
                const float r = formation.sizeX * 0.5f;
                const glm::mat4 model(glm::vec4(u * r, 0.0f), glm::vec4(v * r, 0.0f),
                                      glm::vec4(axis * formation.sizeZ, 0.0f),
                                      glm::vec4(formation.center, 1.0f));

                const glm::mat4 mvp = projection * view * model;
                const GLboolean culling = glIsEnabled(GL_CULL_FACE);
                glDisable(GL_CULL_FACE);
                glUseProgram(spearProgram);
                glUniformMatrix4fv(glGetUniformLocation(spearProgram, "mvp"), 1, GL_FALSE, &mvp[0][0]);
                const GLint colorLocation = glGetUniformLocation(spearProgram, "color");
                glBindVertexArray(spearVAO);

                glUniform4f(colorLocation, 0.4f, 0.75f, 1.0f, 0.3f);   // filled body
                glDrawArrays(GL_TRIANGLES, 0, spearVertexCount);
                glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);             // edges
                glUniform4f(colorLocation, 0.75f, 0.92f, 1.0f, 0.8f);
                glDrawArrays(GL_TRIANGLES, 0, spearVertexCount);
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

                glBindVertexArray(0);
                if (culling) glEnable(GL_CULL_FACE);
                spellPreviewShader->use();   // for the next formation
            } else {
                spellPreviewShader->setInt("uPreviewMode", 1);

                glm::mat4 rotation(1.0f);

                if (formation.type == FormationType::WALL ||
                    formation.type == FormationType::PLATFORM) {
                    glm::vec3 forward = glm::normalize(formation.normal);
                    glm::vec3 up = glm::normalize(formation.up);
                    glm::vec3 right =
                            glm::normalize(glm::cross(forward, up));

                    up = glm::normalize(glm::cross(right, forward));

                    rotation[0] = glm::vec4(right, 0.0f);
                    rotation[1] = glm::vec4(up, 0.0f);
                    rotation[2] = glm::vec4(forward, 0.0f);
                }

                const glm::mat4 model =
                        glm::translate(glm::mat4(1.0f), formation.center) *
                        rotation *
                        glm::scale(
                                glm::mat4(1.0f),
                                glm::vec3(
                                        formation.sizeX,
                                        formation.sizeY,
                                        formation.sizeZ
                                )
                        );

                spellPreviewShader->setMatrix("model", model);

                glBindVertexArray(previewCubeVAO);
                glDrawArrays(GL_TRIANGLES, 0, 36);
                glBindVertexArray(0);
            }
        }
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
    }

    void Game::renderImpactEffects()
    {
        TRACY_CPU_ZONE("Game::renderImpactEffects");
        TRACY_GPU_ZONE("ImpactEffects");

        if (!impactShader || impactParticles.empty()) return;
        glm::vec3 cameraFront = getCameraFront();
        glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
        glm::vec3 cameraRight = glm::normalize(glm::cross(cameraFront, worldUp));
        glm::vec3 cameraUp = glm::normalize(glm::cross(cameraRight, cameraFront));

        float aspect = (windowHeight == 0) ? (float)windowWidth : (float)windowWidth / (float)windowHeight;
        glm::vec3 velocity = characterController->getVelocity();
        float speed = glm::sqrt(velocity.x*velocity.x+velocity.y*velocity.y+velocity.z*velocity.z);
        glm::mat4 projection = glm::perspective(glm::radians((45.0f*(1+(smoothedFovSpeed/(characterController->settings.terminalVelocity/4))))*settings.fov), aspect, nearPlane, farPlane);
        glm::vec3 camUp = getCameraUp();
        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + getCameraFront(), camUp);

        impactInstancesCPU.clear();
        impactInstancesCPU.reserve(std::min(impactParticles.size(), kMaxImpactInstances));

        for (const auto& p : impactParticles) {
            if (!p.active) continue;
            if (impactInstancesCPU.size() >= kMaxImpactInstances) break;

            float t = glm::clamp(p.age / glm::max(0.0001f, p.lifetime), 0.0f, 1.0f);
            float size = glm::mix(p.startSize, p.endSize, t);

            glm::vec4 color = p.color;
            color.a *= (1.0f - t);

            ImpactInstanceGPU inst{};
            inst.pos_size = glm::vec4(p.position, size);
            inst.color = color;
            inst.rot_life_kind = glm::vec4(p.rotation, t, float((int)p.kind), 0.0f);
            impactInstancesCPU.push_back(inst);
        }

        if (impactInstancesCPU.empty()) return;

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);
        glEnable(GL_DEPTH_TEST);

        impactShader->use();
        impactShader->setMatrix("view", view);
        impactShader->setMatrix("projection", projection);
        impactShader->setVec3("uCameraRight", cameraRight);
        impactShader->setVec3("uCameraUp", cameraUp);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, impactNoiseTexId);
        impactShader->setInt("uNoiseTex", 0);

        glBindVertexArray(impactQuadVAO);

        glBindBuffer(GL_ARRAY_BUFFER, impactInstanceVBO);
        glBufferSubData(GL_ARRAY_BUFFER, 0,
                        impactInstancesCPU.size() * sizeof(ImpactInstanceGPU),
                        impactInstancesCPU.data());
        glBindBuffer(GL_ARRAY_BUFFER, 0);

        glDrawArraysInstanced(GL_TRIANGLES, 0, 6, (GLsizei)impactInstancesCPU.size());

        glBindVertexArray(0);

        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
    }

    void Game::renderFluids()
    {
        TRACY_CPU_ZONE("Game::renderFluids");
        TRACY_GPU_ZONE("FluidChunks (total)");
        fluidShader->use();
        fluidShader->setFloat("uBrightness",2.0f*settings.brightness);
        fluidShader->setFloat("uGamma",settings.gamma);

        float aspect = (windowHeight == 0) ? (float)windowWidth : (float)windowWidth / (float)windowHeight;
        glm::vec3 velocity = characterController->getVelocity();
        float speed = glm::sqrt(velocity.x*velocity.x+velocity.y*velocity.y+velocity.z*velocity.z);
        glm::mat4 projection = glm::perspective(glm::radians((45.0f*(1+(smoothedFovSpeed/(characterController->settings.terminalVelocity/4))))*settings.fov), aspect, nearPlane, farPlane);
        glm::vec3 camUp = getCameraUp();
        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + getCameraFront(), camUp);
        glm::mat4 pv = projection * view;

        fluidShader->setMatrix("model", glm::mat4(1.0f));
        fluidShader->setMatrix("mvp", pv);
        fluidShader->setFloat("uTime", (float)glfwGetTime());
        fluidShader->setVec3("viewPos", cameraPos);

        fluidShader->setInt("uNormalYFlip", 0);
        fluidShader->setFloat("uNormalStrength", 1.0f);
        fluidShader->setFloat("uHeightScale", 1.0f);
        fluidShader->setFloat("uAOStrength", 0.5f);

        fluidShader->setVec3("ambientColor", glm::vec3(0.85f));
        fluidShader->setFloat("uTime", (float)glfwGetTime());

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialAlbedoArrayTexId);
        fluidShader->setInt("uAlbedoArray", 0);

        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialNormalArrayTexId);
        fluidShader->setInt("uNormalArray", 1);

        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialRoughArrayTexId);
        fluidShader->setInt("uRoughArray", 2);

        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialAOArrayTexId);
        fluidShader->setInt("uAOArray", 3);

        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_2D_ARRAY, materialHeightArrayTexId);
        fluidShader->setInt("uHeightArray", 4);

        fluidShader->setFloatArray("uMatRoughness", rough.data(), 64);
        fluidShader->setFloatArray("uMatSpecular", spec.data(), 64);
        fluidShader->setFloatArray("uUVScale", uvScale.data(), 64);

        fluidShader->setInt("uFluidDebugMode", 0);
        fluidShader->setFloat("uTerrainFadeStart", farPlane - 5.0f * chunkDist);
        fluidShader->setFloat("uTerrainFadeEnd", farPlane - chunkDist);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, chunkRenderer->ssboLights);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, chunkRenderer->ssboChunkLightIdx);

        fluidShader->setInt("uPass", 0); // 0 = front faces

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);

        glBindVertexArray(chunkRenderer->globalFluidVAO);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, chunkRenderer->fluidIndirectBuffer);

        auto drawFluidBodies = [&]() {
            bool drawn = false;
            for (const auto& spell : spellSystem->spells()) {
                if (!spell.isPhysicsEnabled || spell.physicsBodyId == 0) continue;

                const VoxelPhysicsBody* body = voxelPhysics->getBodyById(spell.physicsBodyId);
                if (!body || !body->active || !body->fluid || !body->renderMesh) continue;

                const PhysicsMeshData& mesh = *body->renderMesh;
                if (!mesh.isValid || mesh.vertexCount <= 0) continue;

                const glm::mat4 model = glm::translate(glm::mat4(1.0f), body->position) *
                                        glm::mat4_cast(body->orientation);
                fluidShader->setMatrix("model", model);
                fluidShader->setMatrix("mvp", pv * model);

                const Chunk* chunk = chunkManager->getChunk(ChunkCoord{
                        worldToChunk(body->position.x),
                        worldToChunk(body->position.y),
                        worldToChunk(body->position.z)});
                fluidShader->setUInt("uLightChunkSlot", chunk ? chunk->gpuSlot : 0u);
                fluidShader->setFloat("uTerrainVisibility", 1.0f);
                fluidShader->setInt("uLodMode", 0);
                fluidShader->setFloat("uLodFade", 0.0f);

                glBindVertexArray(mesh.vao);
                glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(mesh.vertexCount));
                drawn = true;
            }

            if (drawn) {
                fluidShader->setMatrix("model", glm::mat4(1.0f));
                fluidShader->setMatrix("mvp", pv);
                glBindVertexArray(chunkRenderer->globalFluidVAO);
            }
        };


        auto drawFluidChunks = [&]() {
            for (const Chunk* chunk : visibleSlots) {
                if (!chunk->hasFluid) continue;

                const bool fading =
                        !DebugMode1 &&
                        chunk->lodSnapshotSlot != UINT32_MAX &&
                        !(chunk->meshDirty && !chunk->lodOnlyDirty);

                fluidShader->setUInt("uLightChunkSlot", chunk->gpuSlot);
                fluidShader->setFloat("uTerrainVisibility", chunk->terrainFade);
                fluidShader->setFloat("uLodFade", chunk->lodFade);

                if (fading) {
                    fluidShader->setInt("uLodMode", 1);

                    const GLsizeiptr oldOffset =
                            static_cast<GLsizeiptr>(chunk->lodSnapshotSlot) *
                            sizeof(DrawArraysIndirectCommand);

                    glDrawArraysIndirect(
                            GL_TRIANGLES,
                            reinterpret_cast<const void*>(oldOffset)
                    );
                }

                fluidShader->setInt("uLodMode", fading ? 2 : 0);

                const GLsizeiptr offset =
                        static_cast<GLsizeiptr>(chunk->gpuSlot) *
                        sizeof(DrawArraysIndirectCommand);

                glDrawArraysIndirect(
                        GL_TRIANGLES,
                        reinterpret_cast<const void*>(offset)
                );
            }
        };

        drawFluidChunks();
        glDisable(GL_CULL_FACE);
        drawFluidBodies();
        glEnable(GL_CULL_FACE);

        fluidShader->setInt("uPass", 1);
        glCullFace(GL_FRONT);

        drawFluidChunks();
        drawFluidBodies();

        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        glBindVertexArray(0);

        glDisable(GL_BLEND);
        glCullFace(GL_BACK);
        glDisable(GL_CULL_FACE);
    }

////----Helper Functions------------------------------------------------------------------------------------------------------------------------
    Game::RayCastResult Game::rayCastFromCamera(float maxDistance) {
        RayCastResult result;
        result.hit = false;

        glm::vec3 rayDir = glm::normalize(getCameraFront());
        glm::vec3 rayOrigin = cameraPos;

        // Step through the ray
        const float stepSize = VOXEL_SIZE * 0.25f;
        float currentDist = 0.0f;

        while (currentDist < maxDistance) {
            glm::vec3 samplePos = rayOrigin + rayDir * currentDist;

            // Convert to chunk coordinates
            ChunkCoord coord;
            coord.x = worldToChunk(samplePos.x);
            coord.y = worldToChunk(samplePos.y);
            coord.z = worldToChunk(samplePos.z);

            Chunk* chunk = chunkManager->getChunk(coord);
            if (chunk && !chunk->isCleared && chunk->voxelData) {
                // Convert world position to local chunk coordinates
                glm::vec3 chunkMin = getChunkMin(coord);
                glm::ivec3 localPos = glm::ivec3(
                        samplePos.x - chunkMin.x,
                        samplePos.y - chunkMin.y,
                        samplePos.z - chunkMin.z
                );

                // Check bounds
                if (localPos.x >= 0 && localPos.x < CHUNK_SIZE &&
                    localPos.y >= 0 && localPos.y < CHUNK_SIZE &&
                    localPos.z >= 0 && localPos.z < CHUNK_SIZE) {

                    // Check if this voxel is solid
                    if (chunk->voxels(localPos.x,localPos.y,localPos.z).type!=0) {
                        result.hitPosition = samplePos;
                        result.hitNormal = calculateNormalAt(chunk, localPos);
                        result.distance = currentDist;
                        result.voxelMat = chunk->voxels(localPos.x,localPos.y,localPos.z).material;
                        result.hit = true;
                        return result;
                    }
                }
            }

            currentDist += stepSize;
        }

        // If no hit, return a point at max distance along ray
        result.hitPosition = rayOrigin + rayDir * maxDistance;
        result.hitNormal = -rayDir; // Point back toward camera
        result.distance = maxDistance;
        result.hit = false;
        return result;
    }

    glm::vec3 Game::calculateNormalAt(Chunk* chunk, const glm::ivec3& pos) {
        // Simple central differences normal calculation
        if (pos.x <= 0 || pos.x >= CHUNK_SIZE ||
            pos.y <= 0 || pos.y >= CHUNK_SIZE ||
            pos.z <= 0 || pos.z >= CHUNK_SIZE) {
            return glm::vec3(0, 1, 0); // Fallback
        }

        float dx = chunk->voxels(pos.x+1,pos.y,pos.z).density -
                   chunk->voxels(pos.x-1,pos.y,pos.z).density;
        float dy = chunk->voxels(pos.x,pos.y+1,pos.z).density -
                   chunk->voxels(pos.x,pos.y-1,pos.z).density;
        float dz = chunk->voxels(pos.x,pos.y,pos.z+1).density -
                   chunk->voxels(pos.x,pos.y,pos.z-1).density;

        glm::vec3 normal(dx, dy, dz);
        if (glm::length(normal) > 0.0001f) {
            return glm::normalize(normal);
        }
        return glm::vec3(0, 1, 0);
    }

    // New: get mouse delta (single place to read cursor movement)
    glm::vec2 Game::getMouseDelta() {
        double xpos, ypos;
        glfwGetCursorPos(window, &xpos, &ypos);

        glm::dvec2 curPos(xpos, ypos);
        glm::vec2 delta(0.0f, 0.0f);

        if (!hasPreviousMousePos) {
            previousMousePos = curPos;
            hasPreviousMousePos = true;
            return delta;
        }

        glm::dvec2 d = curPos - previousMousePos;
        previousMousePos = curPos;

        // return as floats (x,y)
        delta.x = static_cast<float>(d.x);
        delta.y = static_cast<float>(d.y);
        return delta;
    }


    // -----------------------
    // SDF sampling helpers
    // -----------------------
    float Game::sampleDensityAtWorld(const glm::vec3 &worldPos) const {
        if (!chunkManager) return -10000.0f;
            const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
            int baseCX = worldToChunk(worldPos.x);
            int baseCY = worldToChunk(worldPos.y);
            int baseCZ = worldToChunk(worldPos.z);
            glm::vec3 chunkMin = glm::vec3(baseCX * chunkWorldSize,baseCY * chunkWorldSize,baseCZ * chunkWorldSize);
            glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;
            int ix = static_cast<int>(std::floor(local.x));
            int iy = static_cast<int>(std::floor(local.y));
            int iz = static_cast<int>(std::floor(local.z));
            float fx = local.x - ix;
            float fy = local.y - iy;
            float fz = local.z - iz;

            // gather 8 corner samples by querying the chunk manager (handles chunk boundaries)
            auto sampleCorner = [&](int sx, int sy, int sz)->float {
            // corner world position:
            glm::vec3 cornerWorld = chunkMin + glm::vec3((float)(ix + sx), (float)(iy + sy), (float)(iz + sz)) * VOXEL_SIZE;
            int cx = worldToChunk(cornerWorld.x);
            int cy = worldToChunk(cornerWorld.y);
            int cz = worldToChunk(cornerWorld.z);
            ChunkCoord coord{cx, cy, cz};
            Chunk* chunk = chunkManager->getChunk(coord);
            if (!chunk || chunk->isCleared || !chunk->voxelData) {
                return -1000.0f;
            }
            glm::vec3 localCorner = (cornerWorld - getChunkMin(coord)) / VOXEL_SIZE;
            int lx = glm::clamp((int)std::round(localCorner.x), 0, CHUNK_SIZE);
            int ly = glm::clamp((int)std::round(localCorner.y), 0, CHUNK_SIZE);
            int lz = glm::clamp((int)std::round(localCorner.z), 0, CHUNK_SIZE);
            return chunk->voxels(lx,ly,lz).density;
            };

        float s000 = sampleCorner(0,0,0);
        float s100 = sampleCorner(1,0,0);
        float s010 = sampleCorner(0,1,0);
        float s110 = sampleCorner(1,1,0);
        float s001 = sampleCorner(0,0,1);
        float s101 = sampleCorner(1,0,1);
        float s011 = sampleCorner(0,1,1);
        float s111 = sampleCorner(1,1,1);

        auto lerp = [](float a, float b, float t){ return a + (b - a) * t; };
        float c00 = lerp(s000, s100, fx);
        float c10 = lerp(s010, s110, fx);
        float c01 = lerp(s001, s101, fx);
        float c11 = lerp(s011, s111, fx);

        float c0 = lerp(c00, c10, fy);
        float c1 = lerp(c01, c11, fy);
        return lerp(c0, c1, fz);
        }

        float Game::sampleFluidDensityAtWorld(const glm::vec3 &worldPos) const {
        if (!chunkManager) return -1000.0f;
        const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
        int baseCX = worldToChunk(worldPos.x);
        int baseCY = worldToChunk(worldPos.y);
        int baseCZ = worldToChunk(worldPos.z);
        glm::vec3 chunkMin = glm::vec3(baseCX * chunkWorldSize, baseCY * chunkWorldSize, baseCZ * chunkWorldSize);
        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;
        int ix = static_cast<int>(std::floor(local.x));
        int iy = static_cast<int>(std::floor(local.y));
        int iz = static_cast<int>(std::floor(local.z));
        float fx = local.x - ix;
        float fy = local.y - iy;
        float fz = local.z - iz;

        auto sampleCorner = [&](int sx, int sy, int sz)->float {
            glm::vec3 cornerWorld = chunkMin + glm::vec3((float)(ix + sx), (float)(iy + sy), (float)(iz + sz)) * VOXEL_SIZE;
            int cx = worldToChunk(cornerWorld.x);
            int cy = worldToChunk(cornerWorld.y);
            int cz = worldToChunk(cornerWorld.z);
            ChunkCoord coord{cx, cy, cz};
            Chunk* chunk = chunkManager->getChunk(coord);
            if (!chunk || chunk->isCleared || !chunk->voxelData) {
                return -1000.0f;
            }
            glm::vec3 localCorner = (cornerWorld - getChunkMin(coord)) / VOXEL_SIZE;
            int lx = glm::clamp((int)std::round(localCorner.x), 0, CHUNK_SIZE);
            int ly = glm::clamp((int)std::round(localCorner.y), 0, CHUNK_SIZE);
            int lz = glm::clamp((int)std::round(localCorner.z), 0, CHUNK_SIZE);
            return chunk->voxels(lx,ly,lz).fluidDensity;
        };

        float s000 = sampleCorner(0,0,0);
        float s100 = sampleCorner(1,0,0);
        float s010 = sampleCorner(0,1,0);
        float s110 = sampleCorner(1,1,0);
        float s001 = sampleCorner(0,0,1);
        float s101 = sampleCorner(1,0,1);
        float s011 = sampleCorner(0,1,1);
        float s111 = sampleCorner(1,1,1);

        auto lerp = [](float a, float b, float t){ return a + (b - a) * t; };
        float c00 = lerp(s000, s100, fx);
        float c10 = lerp(s010, s110, fx);
        float c01 = lerp(s001, s101, fx);
        float c11 = lerp(s011, s111, fx);

        float c0 = lerp(c00, c10, fy);
        float c1 = lerp(c01, c11, fy);
        return lerp(c0, c1, fz);
    }

    glm::vec3 Game::sampleNormalAtWorld(const glm::vec3 &worldPos) const {
        const float e = VOXEL_SIZE * 0.5f;
        float dx = sampleDensityAtWorld(worldPos + glm::vec3(e,0,0)) - sampleDensityAtWorld(worldPos - glm::vec3(e,0,0));
        float dy = sampleDensityAtWorld(worldPos + glm::vec3(0,e,0)) - sampleDensityAtWorld(worldPos - glm::vec3(0,e,0));
        float dz = sampleDensityAtWorld(worldPos + glm::vec3(0,0,e)) - sampleDensityAtWorld(worldPos - glm::vec3(0,0,e));
        glm::vec3 g(dx,dy,dz);
        float len = glm::length(g);
        if (len < 1e-6f) return glm::vec3(0.0f, 1.0f, 0.0f);
        return -glm::normalize(g);
        }

     uint32_t Game::sampleMaterialAtWorld(FixedGridChunkManager* chunkManager, const glm::vec3& worldPos) {
        if (!chunkManager) return 0;

        const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
        int cx = static_cast<int>(std::floor(worldPos.x / chunkWorldSize));
        int cy = static_cast<int>(std::floor(worldPos.y / chunkWorldSize));
        int cz = static_cast<int>(std::floor(worldPos.z / chunkWorldSize));

        ChunkCoord coord{cx, cy, cz};
        Chunk* chunk = chunkManager->getChunk(coord);
         if (!chunk || chunk->isCleared || !chunk->voxelData) {
             return 0;
         }

        glm::vec3 chunkMin = glm::vec3(coord.x * chunkWorldSize,
                                       coord.y * chunkWorldSize,
                                       coord.z * chunkWorldSize);

        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;

        int ix = glm::clamp((int)std::round(local.x), 0, CHUNK_SIZE);
        int iy = glm::clamp((int)std::round(local.y), 0, CHUNK_SIZE);
        int iz = glm::clamp((int)std::round(local.z), 0, CHUNK_SIZE);

        return chunk->voxels(ix,iy,iz).material;
    }

    uint8_t Game::sampleTypeAtWorld(FixedGridChunkManager* chunkManager, const glm::vec3& worldPos) {
        if (!chunkManager) return 0;

        const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
        int cx = static_cast<int>(std::floor(worldPos.x / chunkWorldSize));
        int cy = static_cast<int>(std::floor(worldPos.y / chunkWorldSize));
        int cz = static_cast<int>(std::floor(worldPos.z / chunkWorldSize));

        ChunkCoord coord{cx, cy, cz};
        Chunk* chunk = chunkManager->getChunk(coord);
        if (!chunk || chunk->isCleared || !chunk->voxelData) {
            return -1000.0f;
        }

        glm::vec3 chunkMin = glm::vec3(coord.x * chunkWorldSize,
                                       coord.y * chunkWorldSize,
                                       coord.z * chunkWorldSize);

        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;

        int ix = glm::clamp((int)std::round(local.x), 0, CHUNK_SIZE);
        int iy = glm::clamp((int)std::round(local.y), 0, CHUNK_SIZE);
        int iz = glm::clamp((int)std::round(local.z), 0, CHUNK_SIZE);

        return chunk->voxels(ix,iy,iz).type;
    }


    void Game::updateCamera() {
        glm::vec3 targetPos = characterController->getCameraPosition();
        const auto& ccState = characterController->getState();

        glm::vec2 mouseDelta = getMouseDelta();
        if (!paused) {
            float yawAmount   = -mouseDelta.x * cameraSensitivity * settings.sensitivity;
            float pitchAmount = -mouseDelta.y * cameraSensitivity * settings.sensitivity;

            // --- YAW ---
            if (std::abs(yawAmount) > 1e-6f) {
                glm::quat qYaw = glm::angleAxis(glm::radians(yawAmount), cameraUp);
                cameraForward = glm::normalize(qYaw * cameraForward);
                cameraUp = glm::normalize(qYaw * cameraUp);
            }

            cameraRight = glm::normalize(glm::cross(cameraForward, cameraUp));

            // --- PITCH ---
            if (std::abs(pitchAmount) > 1e-6f) {
                glm::quat qPitch = glm::angleAxis(glm::radians(pitchAmount), cameraRight);
                glm::vec3 candidateForward = glm::normalize(qPitch * cameraForward);

                float d = glm::dot(candidateForward, cameraUp);
                if (d > -0.95f && d < 0.95f) {
                    cameraForward = candidateForward;
                    cameraUp = glm::normalize(glm::cross(cameraRight, cameraForward));
                }
            }

            // --- ROLL ---
            float rollAmount = 0.0f;
            const float rollSpeedDeg = 120.0f;

            bool canRoll = !characterController->getState().isSurfaceAdhered ||
                           characterController->getState().isInFluid;

            if (canRoll) {
                if (keyBindings["RollLeft"].isHolding())  rollAmount += rollSpeedDeg * deltaTime;
                if (keyBindings["RollRight"].isHolding()) rollAmount -= rollSpeedDeg * deltaTime;
            }

            if (std::abs(rollAmount) > 1e-6f) {
                glm::quat qRoll = glm::angleAxis(glm::radians(rollAmount), cameraForward);
                cameraUp = glm::normalize(qRoll * cameraUp);
                cameraRight = glm::normalize(glm::cross(cameraForward, cameraUp));
            }

            // --- ALIGNMENT ---
            if (ccState.isSurfaceAdhered && std::abs(rollAmount) < 0.01f) {
                glm::vec3 characterUp = characterController->getUpDirection();
                alignCameraRollToUp(characterUp, deltaTime);
            }
        }

        cameraRight = glm::normalize(glm::cross(cameraForward, cameraUp));
        cameraUp = glm::normalize(glm::cross(cameraRight, cameraForward));
        cameraForward = glm::normalize(glm::cross(cameraUp, cameraRight));

        characterController->setCameraForward(cameraForward);
        characterController->setCameraRight(cameraRight);

        // --- CAMERA POSITION ---
        glm::vec3 desiredCameraPos = characterController->getCameraPosition();

        const float cameraDistance = 0.0f;
        if (cameraDistance > 0.0f) {
            desiredCameraPos = targetPos - cameraForward * cameraDistance;
        }

        float eyeRadius = glm::max(VOXEL_SIZE * 0.12f,
                                   characterController->getRadius() * 0.35f);

        characterController->resolveCameraCollision(desiredCameraPos, eyeRadius);

        float smoothTime = characterController->getState().isSurfaceAdhered ? 0.15f : 0.04f;
        float smoothFactor = 1.0f - exp(-deltaTime / smoothTime);
        cameraPos = cameraPos + (desiredCameraPos - cameraPos) * smoothFactor;

        characterController->resolveCameraCollision(cameraPos, eyeRadius);

        glm::vec3 emergencyNormal;
        float emergencyPen;
        if (characterController->checkCameraCollision(cameraPos, eyeRadius, emergencyNormal, emergencyPen)) {
            cameraPos += emergencyNormal * (emergencyPen + VOXEL_SIZE * 0.05f);
        }

        updatePlayerAudio();
        const bool crystalView =
                skillTree.GetPage(3).skills[7].level > 0 &&
                characterController->getState().isInFluid &&
                sampleMaterialAtWorld(chunkManager.get(), characterController->getPosition()) == 6u;

        // Compiling shaders is slow: only swap when the view changes
        static bool crystalActive = false;
        static const Shader* crystalShader = nullptr;   // detects a replacement elsewhere
        if (crystalActive && voxelShader.get() != crystalShader) crystalActive = false;

        if (crystalView != crystalActive) {
            voxelShader = std::make_unique<Shader>("shaders/voxel.vert",
                    crystalView ? "shaders/crystal.frag" : "shaders/voxel.frag");
            fluidShader = std::make_unique<Shader>("shaders/fluid_voxel.vert",
                    crystalView ? "shaders/crystal.frag" : "shaders/fluid_voxel.frag");
            crystalActive = crystalView;
            crystalShader = voxelShader.get();
        }
    }

    void Game::alignCameraRollToUp(const glm::vec3& worldUp, float deltaTime) {
        glm::vec3 projectedUp = worldUp - cameraForward * glm::dot(worldUp, cameraForward);
        float projectedLen = glm::length(projectedUp);
        if (projectedLen < 0.001f) return;
        projectedUp /= projectedLen;

        float angle = glm::acos(glm::clamp(glm::dot(cameraUp, projectedUp), -1.0f, 1.0f));

        glm::vec3 cross = glm::cross(cameraUp, projectedUp);
        if (glm::dot(cross, cameraForward) < 0.0f) {
            angle = -angle;
        }

        float speed = 8.0f;
        float maxAngle = glm::radians(30.0f);
        float rotation = glm::clamp(angle * speed * deltaTime, -maxAngle, maxAngle);

        if (std::abs(rotation) > 0.001f) {
            glm::quat q = glm::angleAxis(rotation, cameraForward);
            cameraUp = glm::normalize(q * cameraUp);
            cameraRight = glm::normalize(glm::cross(cameraForward, cameraUp));
        }
    }

    void Game::setupSkybox() {
        skyboxShader = std::make_unique<Shader>("shaders/skybox.vert", "shaders/skybox.frag");

        createNoiseTexture();

        float skyboxVertices[] = {
                // positions
                -1.0f, 1.0f, -1.0f,
                -1.0f, -1.0f, -1.0f,
                1.0f, -1.0f, -1.0f,
                1.0f, -1.0f, -1.0f,
                1.0f, 1.0f, -1.0f,
                -1.0f, 1.0f, -1.0f,

                -1.0f, -1.0f, 1.0f,
                -1.0f, -1.0f, -1.0f,
                -1.0f, 1.0f, -1.0f,
                -1.0f, 1.0f, -1.0f,
                -1.0f, 1.0f, 1.0f,
                -1.0f, -1.0f, 1.0f,

                1.0f, -1.0f, -1.0f,
                1.0f, -1.0f, 1.0f,
                1.0f, 1.0f, 1.0f,
                1.0f, 1.0f, 1.0f,
                1.0f, 1.0f, -1.0f,
                1.0f, -1.0f, -1.0f,

                -1.0f, -1.0f, 1.0f,
                -1.0f, 1.0f, 1.0f,
                1.0f, 1.0f, 1.0f,
                1.0f, 1.0f, 1.0f,
                1.0f, -1.0f, 1.0f,
                -1.0f, -1.0f, 1.0f,

                -1.0f, 1.0f, -1.0f,
                1.0f, 1.0f, -1.0f,
                1.0f, 1.0f, 1.0f,
                1.0f, 1.0f, 1.0f,
                -1.0f, 1.0f, 1.0f,
                -1.0f, 1.0f, -1.0f,

                -1.0f, -1.0f, -1.0f,
                -1.0f, -1.0f, 1.0f,
                1.0f, -1.0f, -1.0f,
                1.0f, -1.0f, -1.0f,
                -1.0f, -1.0f, 1.0f,
                1.0f, -1.0f, 1.0f
        };

        glGenVertexArrays(1, &skyboxVAO);
        glGenBuffers(1, &skyboxVBO);

        glBindVertexArray(skyboxVAO);
        glBindBuffer(GL_ARRAY_BUFFER, skyboxVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(skyboxVertices), skyboxVertices, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
        glBindVertexArray(0);
    }

    void Game::createNoiseTexture() {
        const int size = 128;
        std::vector<unsigned char> data(size * size * 3);

        for (int y = 0; y < size; y++) {
            for (int x = 0; x < size; x++) {
                int index = (y * size + x) * 3;

                // Simple random noise
                data[index] = rand() % 128;
                data[index + 1] = rand() % 128;
                data[index + 2] = rand() % 128;
            }
        }

        glGenTextures(1, &cubemapTexture);
        glBindTexture(GL_TEXTURE_2D, cubemapTexture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB, GL_UNSIGNED_BYTE, data.data());
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    }

    void Game::createNebulaCubemap(int size) {
        if (nebulaCubemap != 0) return;

        glGenTextures(1, &nebulaCubemap);
        glBindTexture(GL_TEXTURE_CUBE_MAP, nebulaCubemap);

        // Use HDR-ish storage if you want (optional):
        // internal format GL_RGB16F + type GL_FLOAT gives nicer gradients.
        // But GL_RGB8 is fine too and smaller.
        for (int face = 0; face < 6; ++face) {
            glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face,
                         0,
                         GL_RGB16F,
                         size, size,
                         0,
                         GL_RGB,
                         GL_FLOAT,
                         nullptr);
        }

        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);

        glBindTexture(GL_TEXTURE_CUBE_MAP, 0);

        // FBO + depth renderbuffer for baking
        glGenFramebuffers(1, &skyboxBakeFBO);
        glGenRenderbuffers(1, &skyboxBakeRBO);

        glBindFramebuffer(GL_FRAMEBUFFER, skyboxBakeFBO);
        glBindRenderbuffer(GL_RENDERBUFFER, skyboxBakeRBO);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, size, size);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, skyboxBakeRBO);

        GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            std::cerr << "Skybox bake FBO incomplete, status=" << status << "\n";
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    void Game::bakeNebulaCubemap(int size) {
        if (skyboxBaked) return;

        createNebulaCubemap(size);

        if (!skyboxNebulaBakeShader) {
            skyboxNebulaBakeShader = std::make_unique<Shader>("shaders/skybox.vert",
                                                              "shaders/skybox_nebula_bake.frag");
        }

        // Make sure your cube VAO exists (you already build skyboxVAO in setupSkybox()).
        // So ensure setupSkybox() has run before calling bakeNebulaCubemap().

        const glm::mat4 captureProjection = glm::perspective(glm::radians(90.0f), 1.0f, 0.1f, 10.0f);
        const glm::mat4 captureViews[] = {
                glm::lookAt(glm::vec3(0.0f), glm::vec3( 1.0f, 0.0f, 0.0f), glm::vec3(0.0f,-1.0f, 0.0f)), // +X
                glm::lookAt(glm::vec3(0.0f), glm::vec3(-1.0f, 0.0f, 0.0f), glm::vec3(0.0f,-1.0f, 0.0f)), // -X
                glm::lookAt(glm::vec3(0.0f), glm::vec3( 0.0f, 1.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f)), // +Y
                glm::lookAt(glm::vec3(0.0f), glm::vec3( 0.0f,-1.0f, 0.0f), glm::vec3(0.0f, 0.0f,-1.0f)), // -Y
                glm::lookAt(glm::vec3(0.0f), glm::vec3( 0.0f, 0.0f, 1.0f), glm::vec3(0.0f,-1.0f, 0.0f)), // +Z
                glm::lookAt(glm::vec3(0.0f), glm::vec3( 0.0f, 0.0f,-1.0f), glm::vec3(0.0f,-1.0f, 0.0f))  // -Z
        };

        // Save viewport
        GLint prevViewport[4];
        glGetIntegerv(GL_VIEWPORT, prevViewport);

        glBindFramebuffer(GL_FRAMEBUFFER, skyboxBakeFBO);
        glViewport(0, 0, size, size);

        glDisable(GL_BLEND);
        glEnable(GL_DEPTH_TEST);

        skyboxNebulaBakeShader->use();
        skyboxNebulaBakeShader->setMatrix("projection", captureProjection);

        // bind noise texture the bake shader expects (your existing 2D noise)
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, cubemapTexture); // NOTE: this is your 2D noise texture, confusing name
        skyboxNebulaBakeShader->setInt("noiseTexture", 0);

        // Choose bakeTime. If you want a “base state”, 0 is fine.
        skyboxNebulaBakeShader->setFloat("bakeTime", 0.0f);

        glBindVertexArray(skyboxVAO);

        for (int face = 0; face < 6; ++face) {
            skyboxNebulaBakeShader->setMatrix("view", captureViews[face]);

            glFramebufferTexture2D(GL_FRAMEBUFFER,
                                   GL_COLOR_ATTACHMENT0,
                                   GL_TEXTURE_CUBE_MAP_POSITIVE_X + face,
                                   nebulaCubemap,
                                   0);

            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            // draw the cube; fragment shader writes nebula
            glDrawArrays(GL_TRIANGLES, 0, 36);
        }

        glBindVertexArray(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        // Restore viewport
        glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);

        skyboxBaked = true;
        std::cout << "Baked nebula cubemap at " << size << "x" << size << "\n";
    }

    // 1) Helper to start burn on a chunk (call when you decide it should cleanup)
    void Game::startChunkBurn(gl3::Chunk* chunk, const glm::vec3& chunkCenterWorld,
                              float radiusWorld, float durationSec)
    {
        if (!chunk) return;
        if (chunk->burn.active) return; // important: do not restart

        chunk->burn.active = true;
        chunk->burn.t = 0.0f;
        chunk->burn.duration = durationSec;
        chunk->burn.center = chunkCenterWorld;
        chunk->burn.radius = radiusWorld;
        chunk->burn.noiseScale = 0.18f;
        chunk->burn.edgeWidth  = 0.10f;
        chunk->burn.slowAccum  = 0.0f;
    }

    void Game::startSpellBurn(gl3::SpellEffect& spell, float radiusWorld, float durationSec)
    {
        if (spell.burn.active) return; // important: do not restart

        spell.burn.active = true;
        spell.burn.t = 0.0f;
        spell.burn.duration = durationSec;
        spell.burn.center = spell.center;
        spell.burn.radius = radiusWorld;
        spell.burn.noiseScale = 0.22f;
        spell.burn.edgeWidth  = 0.10f;
        spell.burn.slowAccum  = 0.0f;
    }


    // 0..1 burn progress (but use curve in shader uniform)
    float Game::burn01(float t, float duration) {
        if (duration <= 1e-4f) return 1.0f;
        return glm::clamp(t / duration, 0.0f, 1.0f);
    }


    void Game::CreateFullscreenTriangle(GLuint& vao, GLuint& vbo)
    {
        // Fullscreen triangle (no index buffer)
        // positions (x,y) + uvs (u,v)
        const float verts[] = {
                //  x,  y,   u,  v
                -1.f, -1.f, 0.f, 0.f,
                3.f, -1.f, 2.f, 0.f,
                -1.f,  3.f, 0.f, 2.f
        };

        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);

        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);

        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));

        glBindVertexArray(0);
    }

    void Game::spawnEnemyLaunchSphere(const glm::vec3& start,
                                      const glm::vec3& target,
                                      float radiusWorld,
                                      float speedWorld,
                                      glm::vec3 color, int material)
    {
        float searchRadius = radiusWorld*4;
        if(material==9)
        {
            searchRadius=glm::pow(radiusWorld,3);
        }
        FormationParams params = FormationParams::Sphere(start, radiusWorld);
        spellSystem->castSphere(
                params.center,
                params.radius,
                material,
                speedWorld,
                glm::normalize(target - start),
                searchRadius,makeVoxelTypeMask({1})
        );
        //castSpellWithFormation(center, searchRadius, material, strength, params);
        //SpellCastRequest req = buildSpellCastRequestSnapshot(start, searchRadius, 0, 5, params);
        //req.physicsEnabled = true;
        //req.launchDir = glm::normalize(target-start);
        //req.launchSpeed = speedWorld * VOXEL_SIZE;
        //req.lifetime = 20.0f;
        //spellCastAsync->enqueueOrReplaceQueued(std::move(req));
    }

    ///Impact Effects::
    void Game::spawnImpactEffect(const glm::vec3& hitPos,
                                 const glm::vec3& hitNormal,
                                 float impactSpeed,
                                 float removedVoxelEstimate,
                                 const glm::vec3& tint)
    {
        std::cout<<impactParticles.size()<<" Particles\n";

        // Normalize impact into 0..1-ish range
        float strength01 = glm::clamp(glm::sqrt(impactSpeed) / (30.0f * VOXEL_SIZE), 0.0f, 1.0f);

        // Let voxel removal contribute too
        float removal01 = glm::clamp(removedVoxelEstimate / 100.0f, 0.0f, 1.0f);

        float combined = glm::clamp(strength01 * 0.7f + removal01 * 0.3f, 0.0f, 1.0f);

        if (strength01 < 0.25f) {
            // LIGHT: flash only (no smoke)
            spawnImpactPresetLarge(hitPos, hitNormal, strength01, tint);
        } else if (strength01 < 0.65f) {
            // MEDIUM: larger flash + light smoke
            spawnImpactPresetLarge(hitPos, hitNormal, strength01, tint);
        } else {
            // STRONG: largest flash + strong smoke
            spawnImpactPresetLarge(hitPos, hitNormal, strength01, tint);
        }
    }

    void Game::spawnImpactPresetSmall(const glm::vec3& hitPos,
                                      const glm::vec3& hitNormal,
                                      float strength01,
                                      const glm::vec3& tint)
    {
        (void)tint; // unused for flash-only small preset

        // LIGHT: flash only, no smoke
        ImpactParticle flash;
        flash.position = hitPos + hitNormal * (0.9f * VOXEL_SIZE);
        flash.velocity = glm::vec3(0.0f);
        flash.color = glm::vec4(1.0f, 0.30f, 0.18f, 0.85f); // red flash
        flash.age = 0.0f;
        flash.lifetime = glm::mix(0.10f, 0.2f, strength01);
        flash.startSize = 2.4f * VOXEL_SIZE;
        flash.endSize = glm::mix(3.4f, 3.4f, strength01) * VOXEL_SIZE;
        flash.rotation = ((float)rand() / (float)RAND_MAX) * glm::two_pi<float>();
        flash.rotationSpeed = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * 1.5f;
        flash.kind = 1;
        impactParticles.push_back(flash);
    }

    void Game::spawnImpactPresetMedium(const glm::vec3& hitPos,
                                       const glm::vec3& hitNormal,
                                       float strength01,
                                       const glm::vec3& tint)
    {
        // MEDIUM: light smoke
        const int smokeCount = 8 + (int)(strength01 * 6.0f);

        for (int i = 0; i < smokeCount; ++i) {
            float rx = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
            float ry = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
            float rz = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;

            glm::vec3 randDir = glm::normalize(glm::vec3(rx, ry, rz) + hitNormal * 1.7f);

            ImpactParticle p;
            p.position = hitPos + hitNormal * (1.0f * VOXEL_SIZE);
            p.velocity = randDir * glm::mix(1.8f, 4.2f, strength01) * VOXEL_SIZE;
            p.color = glm::vec4(tint * 0.95f, 0.018f); // light smoke alpha
            p.age = 0.0f;
            p.lifetime = glm::mix(0.40f, 0.95f, strength01);
            p.startSize = 0.40f * VOXEL_SIZE;
            p.endSize = glm::mix(1.8f, 3.6f, strength01) * VOXEL_SIZE;
            p.rotation = ((float)rand() / (float)RAND_MAX) * glm::two_pi<float>();
            p.rotationSpeed = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * 2.2f;
            p.kind = 0;
            impactParticles.push_back(p);
        }

        // MEDIUM: larger red flash
        ImpactParticle flash;
        flash.position = hitPos + hitNormal * (1.0f * VOXEL_SIZE);
        flash.velocity = glm::vec3(0.0f);
        flash.color = glm::vec4(1.0f, 0.28f, 0.16f, 0.90f); // red flash
        flash.age = 0.0f;
        flash.lifetime = 0.3f;
        flash.startSize = 4.2f * VOXEL_SIZE;
        flash.endSize = 5.2f * VOXEL_SIZE;
        flash.rotation = ((float)rand() / (float)RAND_MAX) * glm::two_pi<float>();
        flash.rotationSpeed = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * 1.8f;
        flash.kind = 1;
        impactParticles.push_back(flash);
    }

    void Game::spawnImpactPresetLarge(const glm::vec3& hitPos,
                                      const glm::vec3& hitNormal,
                                      float strength01,
                                      const glm::vec3& tint)
    {
        // STRONG: strong smoke
        const int smokeCount = 5;

        for (int i = 0; i < smokeCount; ++i) {
            float rx = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
            float ry = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
            float rz = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;

            glm::vec3 randDir = glm::normalize(glm::vec3(rx, ry, rz) + hitNormal * 2.0f);

            ImpactParticle p;
            p.position = hitPos + hitNormal * (0.6f * VOXEL_SIZE);
            p.velocity = randDir * glm::mix(3.0f, 7.5f, strength01) * VOXEL_SIZE;
            p.color = glm::vec4(tint * 0.9f, 0.05f); // strong smoke alpha
            p.age = 0.0f;
            p.lifetime = glm::mix(1.5f, 4.6f, strength01);
            p.startSize = 3.6f * VOXEL_SIZE;
            p.endSize = glm::mix(20.0f, 100.0f, strength01) * VOXEL_SIZE;
            p.rotation = ((float)rand() / (float)RAND_MAX) * glm::two_pi<float>();
            p.rotationSpeed = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * 3.0f;
            p.kind = 0;
            impactParticles.push_back(p);
        }

        // STRONG: biggest red flash
        ImpactParticle flash;
        flash.position = hitPos;
        flash.velocity = glm::vec3(0.0f);
        flash.color = glm::vec4(1.0f, 0.24f, 0.14f, 0.98f); // red flash
        flash.age = 0.0f;
        flash.lifetime = 0.4f;
        flash.startSize = 5.8f * VOXEL_SIZE;
        flash.endSize = 6.8f * VOXEL_SIZE;
        flash.rotation = ((float)rand() / (float)RAND_MAX) * glm::two_pi<float>();
        flash.rotationSpeed = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * 4.0f;
        flash.kind = 1;
        impactParticles.push_back(flash);
    }

    glm::vec3 Game::getCameraUp() const {
        return glm::normalize(cameraUp);
    }


    void Game::initSpeedLinesShader() {
        try {
            speedLinesShader = std::make_unique<Shader>(
                    resolveAssetPath("shaders/speedlines.vert"),
                    resolveAssetPath("shaders/speedlines.frag")
            );
            //std::cout << "Speed lines shader loaded successfully\n";
        } catch (const std::exception& e) {
            std::cerr << "Failed to load speed lines shader: " << e.what() << "\n";
            speedLinesShader = nullptr;
        }
    }

    bool Game::renderSpeedLines(
            GLuint inputTexture,
            GLuint destinationFBO)
    {
        if (!speedLinesShader || !enableSpeedLines)
        {
            std::cout<<"no Shader found\n";
            return false;
        }


        glm::vec3 velocity = characterController->getVelocity();

        float speed =
                glm::length(velocity);


        const float maxSpeed =
                characterController->settings.terminalVelocity / 2.5f;


        float normalizedSpeed =
                glm::clamp(speed / maxSpeed,0.0f,1.5f)
                * speedLinesIntensity;


        if(normalizedSpeed < 0.05f)
        {
           return false;
        }

        beginPostProcess(destinationFBO);

        speedLinesShader->use();

        speedLinesShader->setInt("uSceneTexture", 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, inputTexture);

        speedLinesShader->setVec3("uVelocity3D", velocity);
        speedLinesShader->setFloat("uSpeed", normalizedSpeed);
        speedLinesShader->setFloat("uTime", (float)glfwGetTime());

        float aspect = (float)windowWidth / (float)windowHeight;
        glm::mat4 projection = glm::perspective(glm::radians((45.0f*(1+(smoothedFovSpeed/(characterController->settings.terminalVelocity/4))))*settings.fov), aspect, nearPlane, farPlane);
        glm::vec3 camUp = getCameraUp();
        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + getCameraFront(), camUp);

        speedLinesShader->setMatrix("uView", view);
        speedLinesShader->setMatrix("uProjection", projection);
        speedLinesShader->setVec3("uCameraPos", cameraPos);

        speedLinesShader->setFloat("uLineCount", 12.0f);
        speedLinesShader->setFloat("uLineWidth", 0.05f);
        speedLinesShader->setFloat("uLineSharpness", 0.95f);
        speedLinesShader->setFloat("uInnerRadius", 0.30f);
        speedLinesShader->setFloat("uOuterFade", 0.50f);
        speedLinesShader->setFloat("uVignetteStrength", 0.4f);
        speedLinesShader->setFloat("uLineOpacity", 0.7f);

        glm::vec3 lineColor = glm::vec3(1.0f, 1.0f, 1.0f);

        if (characterController->getState().isSprinting) {
            lineColor = glm::vec3(0.3f, 0.7f, 1.0f);
            speedLinesShader->setFloat("uLineCount", 22.0f);
            speedLinesShader->setFloat("uLineWidth", 0.075f);
            speedLinesShader->setFloat("uInnerRadius", 0.20f);
            speedLinesShader->setFloat("uOuterFade", 0.50f);
            speedLinesShader->setFloat("uVignetteStrength", 0.4f);
            speedLinesShader->setFloat("uLineOpacity", 0.9f);
        }
        if (characterController->getState().isAirSlamming) {
            lineColor = glm::vec3(1.0f, 0.3f, 0.3f);
            speedLinesShader->setFloat("uLineCount", 18.0f);
            speedLinesShader->setFloat("uLineWidth", 0.09f);
            speedLinesShader->setFloat("uInnerRadius", 0.25f);
            speedLinesShader->setFloat("uOuterFade", 0.50f);
            speedLinesShader->setFloat("uVignetteStrength", 0.4f);
            speedLinesShader->setFloat("uLineOpacity", 0.8f);
        }

        speedLinesShader->setVec3("uLineColor", lineColor);

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

        glBindVertexArray(postVAO);
        glDrawArrays(GL_TRIANGLES,0,3);
        glBindVertexArray(0);


        glDepthMask(GL_TRUE);
        glEnable(GL_DEPTH_TEST);

        return true;
    }

    bool Game::renderDamageFeedback(GLuint sceneTexture, GLuint destinationFBO)
    {
        if(!damageShader)
        {
            std::cout << "no Damage Shader found\n";
            return false;
        }

        float now = glfwGetTime();

        float intensity = 0.0f;
        glm::vec2 direction(0.0f);

        glm::vec2 accumulatedDirection(0.0f);
        float totalWeight = 0.0f;


        glm::vec3 right =
                characterController->getState().cameraRight;

        glm::vec3 up =
                characterController->getUpDirection();


        for(auto& dmg : playerDamageFeedback)
        {
            float age = now - dmg.time;

            if(age < dmg.duration)
            {
                float fade =
                        1.0f - (age / dmg.duration);


                float weight =
                        dmg.amount* 55 * fade;


                glm::vec3 dir =
                        dmg.worldPosition - cameraPos;


                glm::vec2 screenDir(
                        glm::dot(dir, right),
                        glm::dot(dir, up)
                );


                accumulatedDirection +=
                        screenDir * weight;


                intensity += weight;

                totalWeight += weight;
            }
        }


        playerDamageFeedback.erase(
                std::remove_if(
                        playerDamageFeedback.begin(),
                        playerDamageFeedback.end(),
                        [&](DamageInstance& d)
                        {
                            return now - d.time > d.duration;
                        }),
                playerDamageFeedback.end()
        );


        if(intensity < 0.01f)
        {
            return false;
        }


        if(totalWeight > 0.001f)
        {
            direction =
                    accumulatedDirection / totalWeight;
        }
        else
        {
            direction = glm::vec2(0.0f, 1.0f);
        }


        if (glm::length(direction) > 0.001f)
            direction = glm::normalize(direction);
        else
            direction = glm::vec2(0.0f, 1.0f);



        glBindFramebuffer(GL_FRAMEBUFFER, destinationFBO);
        glViewport(0, 0, windowWidth, windowHeight);

        glDisable(GL_BLEND);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);

        glClear(GL_COLOR_BUFFER_BIT);


        damageShader->use();


        glActiveTexture(GL_TEXTURE0);

        glBindTexture(
                GL_TEXTURE_2D,
                sceneTexture
        );

        damageShader->setInt(
                "uSceneTexture",
                0
        );


        damageShader->setFloat(
                "uTime",
                now
        );


        float visualIntensity =
                glm::clamp(
                        intensity / 50.0f,
                        0.0f,
                        1.0f
                );

        damageShader->setFloat(
                "uDamageIntensity",
                visualIntensity
        );


        damageShader->setVec2(
                "uDamageDirection",
                direction
        );


        glBindVertexArray(postVAO);

        glDrawArrays(
                GL_TRIANGLES,
                0,
                3
        );

        glBindVertexArray(0);


        glDepthMask(GL_TRUE);

        return true;
    }

    void Game::renderSpellHeatTrails()
    {
        if (!spellSystem || !voxelPhysics || spellSystem->spells().empty()) return;

        if (!spellHeatTrailShader) {
            spellHeatTrailShader = std::make_unique<Shader>(
                    "shaders/spell_heat_trail.vert",
                    "shaders/spell_heat_trail.frag"
            );
        }

        if (!spellHeatTrailVAO) {
            glGenVertexArrays(1, &spellHeatTrailVAO);
        }

        const float aspect = windowHeight > 0
                             ? static_cast<float>(windowWidth) / static_cast<float>(windowHeight)
                             : 1.0f;

        const float cameraSpeed = glm::length(characterController->getVelocity());
        const float fov = 45.0f *
                          (1.0f + smoothedFovSpeed / (characterController->settings.terminalVelocity / 4.0f)) *
                          settings.fov;

        const glm::mat4 projection =
                glm::perspective(glm::radians(fov), aspect, nearPlane, farPlane);
        const glm::mat4 view =
                glm::lookAt(cameraPos, cameraPos + getCameraFront(), getCameraUp());

        const GLboolean blendEnabled = glIsEnabled(GL_BLEND);
        const GLboolean depthEnabled = glIsEnabled(GL_DEPTH_TEST);
        const GLboolean cullEnabled = glIsEnabled(GL_CULL_FACE);

        GLboolean depthMask;
        GLint srcRgb, dstRgb, srcAlpha, dstAlpha;
        GLint equationRgb, equationAlpha, oldVao, oldProgram;

        glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);
        glGetIntegerv(GL_BLEND_SRC_RGB, &srcRgb);
        glGetIntegerv(GL_BLEND_DST_RGB, &dstRgb);
        glGetIntegerv(GL_BLEND_SRC_ALPHA, &srcAlpha);
        glGetIntegerv(GL_BLEND_DST_ALPHA, &dstAlpha);
        glGetIntegerv(GL_BLEND_EQUATION_RGB, &equationRgb);
        glGetIntegerv(GL_BLEND_EQUATION_ALPHA, &equationAlpha);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &oldVao);
        glGetIntegerv(GL_CURRENT_PROGRAM, &oldProgram);

        glEnable(GL_BLEND);
        glBlendEquation(GL_FUNC_ADD);
        glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glDisable(GL_CULL_FACE);

        spellHeatTrailShader->use();
        spellHeatTrailShader->setMatrix("uViewProjection", projection * view);
        spellHeatTrailShader->setFloat("uTime", static_cast<float>(glfwGetTime()));
        glBindVertexArray(spellHeatTrailVAO);

        for (const auto& spell : spellSystem->spells()) {
            if (!spell.isPhysicsEnabled || spell.physicsBodyId == 0) continue;

            VoxelPhysicsBody* body = voxelPhysics->getBodyById(spell.physicsBodyId);
            if (!body || !body->active || !body->renderMesh ||
                !body->renderMesh->isValid || body->renderMesh->vertexCount <= 0) {
                continue;
            }

            const float speed = glm::length(body->velocity);
            const float heat = glm::smoothstep(
                    20.0f * VOXEL_SIZE,
                    160.0f * VOXEL_SIZE,
                    speed
            );

            if (heat <= 0.0f || speed <= 0.0001f) continue;

            const glm::vec3 direction = body->velocity / speed;
            glm::vec3 side = glm::cross(direction, cameraPos - body->position);

            if (glm::dot(side, side) < 1e-8f) {
                const glm::vec3 axis = std::abs(direction.y) < 0.9f
                                       ? glm::vec3(0.0f, 1.0f, 0.0f)
                                       : glm::vec3(1.0f, 0.0f, 0.0f);

                side = glm::cross(direction, axis);
            }

            side = glm::normalize(side);

            const float radius = glm::clamp(
                    body->radius,
                    0.25f * VOXEL_SIZE,
                    80.0f * VOXEL_SIZE
            );

            spellHeatTrailShader->setVec3(
                    "uHead", body->position - direction * radius * 0.45f
            );
            spellHeatTrailShader->setVec3("uDirection", direction);
            spellHeatTrailShader->setVec3("uSide", side);
            spellHeatTrailShader->setFloat("uLength", radius * (1.5f + 4.0f * heat));
            spellHeatTrailShader->setFloat("uWidth", radius * 1.4f);
            spellHeatTrailShader->setFloat("uHeat", heat);

            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }

        glBindVertexArray(static_cast<GLuint>(oldVao));
        glUseProgram(static_cast<GLuint>(oldProgram));
        glBlendFuncSeparate(srcRgb, dstRgb, srcAlpha, dstAlpha);
        glBlendEquationSeparate(equationRgb, equationAlpha);
        glDepthMask(depthMask);

        if (!blendEnabled) glDisable(GL_BLEND);
        if (!depthEnabled) glDisable(GL_DEPTH_TEST);
        if (cullEnabled) glEnable(GL_CULL_FACE);
    }

    void Game::createPhysicsMeshData(gl3::PhysicsMeshData& out,
                                     const std::vector<glm::vec3>& vertices,
                                     const std::vector<glm::vec3>& normals,
                                     const std::vector<glm::vec3>& colors,
                                     const std::vector<glm::vec2>& uvs,
                                     const std::vector<uint32_t>& flags)
    {
        if (vertices.empty()) return;

        if (out.vao) { glDeleteVertexArrays(1, &out.vao); out.vao = 0; }
        if (out.vbo) { glDeleteBuffers(1, &out.vbo); out.vbo = 0; }

        out.vertices = vertices;
        out.normals  = normals;
        out.colors   = colors;
        out.vertexCount = vertices.size();
        out.isValid = true;

        struct EnemyVertex {
            glm::vec3 pos;
            glm::vec3 normal;
            glm::vec3 color;
            glm::vec2 uv;
            uint32_t flags;
        };

        std::vector<EnemyVertex> packed;
        packed.reserve(vertices.size());

        for (size_t i = 0; i < vertices.size(); ++i) {
            EnemyVertex v{};
            v.pos   = vertices[i];
            v.normal = (i < normals.size()) ? normals[i] : glm::vec3(0,1,0);
            v.color  = (i < colors.size())  ? colors[i]  : glm::vec3(1,0,1);
            v.uv     = (i < uvs.size())     ? uvs[i]     : glm::vec2(0.0f);
            v.flags  = (i < flags.size())   ? flags[i]   : (7u << 1u);
            packed.push_back(v);
        }

        glGenVertexArrays(1, &out.vao);
        glGenBuffers(1, &out.vbo);

        glBindVertexArray(out.vao);
        glBindBuffer(GL_ARRAY_BUFFER, out.vbo);
        glBufferData(GL_ARRAY_BUFFER, packed.size() * sizeof(EnemyVertex), packed.data(), GL_STATIC_DRAW);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(EnemyVertex), (void*)offsetof(EnemyVertex, pos));

        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(EnemyVertex), (void*)offsetof(EnemyVertex, normal));

        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(EnemyVertex), (void*)offsetof(EnemyVertex, color));

        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, sizeof(EnemyVertex), (void*)offsetof(EnemyVertex, uv));

        glEnableVertexAttribArray(4);
        glVertexAttribIPointer(4, 1, GL_UNSIGNED_INT, sizeof(EnemyVertex), (void*)offsetof(EnemyVertex, flags));

        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    void Game::appendSpellBillboards(std::vector<SunInstance>& out)
    {
        for (const auto& spell : spellSystem->spells()) {
            if (!spell.isPhysicsEnabled || !spell.physicsBody) continue;

            const auto& vol = spell.destruct.volume;
            const glm::vec3 bodyPos = spell.physicsBody->position;
            const glm::vec3 centerLocal = spell.destruct.localCenterOffsetWorld;

            glm::vec3 sumPos(0.0f);
            glm::vec3 sumColor(0.0f);
            int count = 0;

            for (int z = 0; z < vol.dims.z; ++z)
                for (int y = 0; y < vol.dims.y; ++y)
                    for (int x = 0; x < vol.dims.x; ++x) {
                        const auto& c = vol.at(x,y,z);

                        if (c.density < 0.0f) continue;
                        if (c.material != 9u && c.type != 2u) continue;

                        glm::vec3 localP = glm::vec3(x,y,z) * vol.voxelSize - centerLocal;
                        glm::vec3 worldP = bodyPos + localP; // add rotation later if needed

                        sumPos += worldP;
                        sumColor += c.color;
                        ++count;
                    }

            if (count > 0) {
                SunInstance inst;
                inst.position = sumPos / float(count);
                inst.color = sumColor / float(count);
                inst.scale = std::sqrt((float)count) * vol.voxelSize * 0.75f;
                inst.distanceFade = false;
                out.push_back(inst);
            }
        }
    }

    CollisionDecision Game::decideCollisionResponse(
            const gl3::VoxelPhysicsBody& self,
            const gl3::VoxelPhysicsBody* other,
            const glm::vec3& hitPos,
            const glm::vec3& hitNormal,
            float impactSpeed) const
    {
        (void)hitPos; (void)hitNormal; (void)impactSpeed;

        CollisionDecision d{};
        const auto& rule = materialRules[self.material];

        if (!other && !rule.collideWorld) { d.ignoreCollision = true; return d; }
        if ( other && !rule.collideBodies) { d.ignoreCollision = true; return d; }

        if (self.fluid || (other && other->fluid)) return d;

        switch (rule.mode) {
            case MaterialCollisionMode::StickOnWorld:
                if (!other) { d.resolvePhysics = false; d.stick = true; }
                break;

            case MaterialCollisionMode::StickOnBody:
                if (other) { d.resolvePhysics = false; d.stick = true; }
                break;

            case MaterialCollisionMode::StickOnAll:
                d.resolvePhysics = false; d.stick = true;
                break;

            case MaterialCollisionMode::PassThroughFirstBody:
                if (other && self.bodiesCanPassThrough > 0) {
                    d.ignoreCollision = true;
                    d.keepFlying = true;
                    d.resolvePhysics = false;
                }
                break;

            case MaterialCollisionMode::CollidePlayerOnly:
                d.ignoreCollision = true;
                break;

            case MaterialCollisionMode::DestroyTargetKeepFlying:
                if (!other) {
                    d.resolvePhysics = false;
                    d.keepFlying = true;
                    d.destroyWorld = true;
                    d.destroyWorldSolidOnly = true;
                    d.worldDestroyType = 0;
                    d.worldDestroyRadius = 2;
                } else {
                    d.destroyOther = true;
                    d.keepFlying = true;
                    d.resolvePhysics = false;
                }
                break;

            default:
                break;
        }

        // layered behavior
        if (rule.convertOnStick && d.stick) {
            if (other) d.convertOtherBody = true;
            else       d.convertWorld = true;
        }


        return d;
    }

    uint64_t Game::digWormTerrain(const glm::vec3& from, const glm::vec3& to, float radius)
    {
        if (!chunkManager || radius <= 0.0f) return 0;
        const float chunkSize = CHUNK_SIZE * VOXEL_SIZE;
        const glm::vec3 lower = glm::min(from, to) - glm::vec3(radius);
        const glm::vec3 upper = glm::max(from, to) + glm::vec3(radius);
        const glm::ivec3 first = glm::ivec3(glm::ceil(lower / chunkSize)) - glm::ivec3(1);
        const glm::ivec3 last = glm::ivec3(glm::floor(upper / chunkSize));
        const glm::vec3 delta = to - from;
        const float lengthSquared = glm::dot(delta, delta);
        std::set<std::tuple<int, int, int>> consumed;
        std::vector<ChunkCoord> modified;
        for (int cx = first.x; cx <= last.x; ++cx)
            for (int cy = first.y; cy <= last.y; ++cy)
                for (int cz = first.z; cz <= last.z; ++cz) {
                    const ChunkCoord coord{cx, cy, cz};
                    Chunk* chunk = chunkManager->getChunk(coord);
                    if (!chunk || chunk->isCleared || !chunk->voxelData) continue;
                    const glm::vec3 origin = chunkManager->getChunkMin(coord);
                    const glm::ivec3 lo = glm::max(glm::ivec3(0),
                                                   glm::ivec3(glm::ceil((lower - origin) / VOXEL_SIZE)));
                    const glm::ivec3 hi = glm::min(glm::ivec3(CHUNK_SIZE),
                                                   glm::ivec3(glm::floor((upper - origin) / VOXEL_SIZE)));
                    bool changed = false;
                    for (int x = lo.x; x <= hi.x; ++x)
                        for (int y = lo.y; y <= hi.y; ++y)
                            for (int z = lo.z; z <= hi.z; ++z) {
                                Voxel& voxel = chunk->voxels(x, y, z);
                                if (voxel.type != 1u && voxel.type != 2u) continue;
                                const glm::vec3 point = origin + glm::vec3(x, y, z) * VOXEL_SIZE;
                                const float t = lengthSquared > 1e-12f
                                                ? glm::clamp(glm::dot(point - from, delta) / lengthSquared, 0.0f, 1.0f)
                                                : 0.0f;
                                const float cut = glm::length(point - (from + t * delta)) - radius;
                                if (cut >= 0.0f || cut >= voxel.density) continue;
                                if (voxel.density >= 0.0f && voxel.material == 7u)
                                    consumed.emplace(cx * CHUNK_SIZE + x,
                                                     cy * CHUNK_SIZE + y,
                                                     cz * CHUNK_SIZE + z);
                                voxel.density = cut;
                                if (voxel.density < -0.5f) voxel.type = 0u;
                                changed = true;
                            }
                    if (changed) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        chunk->updateTypeFlags();
                        modified.push_back(coord);
                    }
                }
        for (const ChunkCoord& coord : modified) markChunkModified(coord);
        return static_cast<uint64_t>(consumed.size());
    }

    void Game::convertWorldToMaterial(const glm::vec3& center, float radius, uint32_t material)
    {
        if (!chunkManager) return;

        const float r2 = radius * radius;

        const int minCX = worldToChunk(center.x - radius);
        const int maxCX = worldToChunk(center.x + radius);
        const int minCY = worldToChunk(center.y - radius);
        const int maxCY = worldToChunk(center.y + radius);
        const int minCZ = worldToChunk(center.z - radius);
        const int maxCZ = worldToChunk(center.z + radius);

        std::vector<ChunkCoord> touched;
        touched.reserve(64);

        for (int cx = minCX; cx <= maxCX; ++cx)
            for (int cy = minCY; cy <= maxCY; ++cy)
                for (int cz = minCZ; cz <= maxCZ; ++cz)
                {
                    ChunkCoord cc{cx,cy,cz};
                    Chunk* chunk = chunkManager->getOrCreateChunk(cc);
                    if (!chunk || chunk->isCleared|| !chunk->voxelData) {
                        continue;
                    }

                    const glm::vec3 cmin = getChunkMin(cc);
                    bool any = false;

                    for (int vx = 0; vx <= CHUNK_SIZE; ++vx) {
                        const float wx = cmin.x + vx * VOXEL_SIZE;
                        const float dx = wx - center.x;
                        const float dx2 = dx * dx;

                        for (int vy = 0; vy <= CHUNK_SIZE; ++vy) {
                            const float wy = cmin.y + vy * VOXEL_SIZE;
                            const float dy = wy - center.y;
                            const float dy2 = dy * dy;
                            if (dx2 + dy2 > r2) continue;

                            for (int vz = 0; vz <= CHUNK_SIZE; ++vz) {
                                const float wz = cmin.z + vz * VOXEL_SIZE;
                                const float dz = wz - center.z;
                                const float d2 = dx2 + dy2 + dz * dz;
                                if (d2 > r2) continue;

                                Voxel& v = chunk->voxels(vx,vy,vz);

                                // Make voxel solid
                                v.type = 1;
                                v.material = material;

                                v.density = glm::max(v.density, 1.0f);

                                any = true;

                                if(v.material==4)
                                {
                                    v.color= glm::vec3(0.7, 0.7, 0.0);
                                }
                                else if(v.material==5)
                                {
                                    v.color= glm::vec3(0.0, 0.0, 1.0);
                                }
                                else if(v.material==7)
                                {
                                    v.color= glm::vec3(1.0, 0.0, 0.0);
                                }
                                else if(v.material==8)
                                {
                                    v.color= glm::vec3(1.0, 0.6, 0.0);
                                }
                            }
                        }
                    }

                    if (any) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(cc);
                    }
                }

        for (const auto& c : touched) {
            markChunkModified(c);
        }
    }

    int Game::consumeWorldOfMaterial(const glm::vec3& center, float radius, uint32_t material)
    {
        if (!chunkManager) return 0;

        int amount = 0;
        const float r2 = radius * radius;

        const int minCX = worldToChunk(center.x - radius);
        const int maxCX = worldToChunk(center.x + radius);
        const int minCY = worldToChunk(center.y - radius);
        const int maxCY = worldToChunk(center.y + radius);
        const int minCZ = worldToChunk(center.z - radius);
        const int maxCZ = worldToChunk(center.z + radius);

        std::vector<ChunkCoord> touched;
        touched.reserve(64);

        for (int cx = minCX; cx <= maxCX; ++cx)
            for (int cy = minCY; cy <= maxCY; ++cy)
                for (int cz = minCZ; cz <= maxCZ; ++cz)
                {
                    ChunkCoord cc{cx,cy,cz};
                    Chunk* chunk = chunkManager->getOrCreateChunk(cc);
                    if (!chunk || chunk->isCleared|| !chunk->voxelData) {
                        continue;
                    }
                    const glm::vec3 cmin = getChunkMin(cc);
                    bool any = false;

                    for (int vx = 0; vx <= CHUNK_SIZE; ++vx) {
                        const float wx = cmin.x + vx * VOXEL_SIZE;
                        const float dx = wx - center.x;
                        const float dx2 = dx * dx;

                        for (int vy = 0; vy <= CHUNK_SIZE; ++vy) {
                            const float wy = cmin.y + vy * VOXEL_SIZE;
                            const float dy = wy - center.y;
                            const float dy2 = dy * dy;
                            if (dx2 + dy2 > r2) continue;

                            for (int vz = 0; vz <= CHUNK_SIZE; ++vz) {
                                const float wz = cmin.z + vz * VOXEL_SIZE;
                                const float dz = wz - center.z;
                                const float d2 = dx2 + dy2 + dz * dz;
                                if (d2 > r2) continue;

                                Voxel& v = chunk->voxels(vx,vy,vz);
                                if (!v.isSolid()) continue;

                                v.type = 0;
                                v.material=0;
                                v.density = -1.0;

                                any = true;
                                amount++;
                            }
                        }
                    }

                    if (any) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(cc);
                    }
                }

        for (const auto& c : touched) {
            markChunkModified(c);
        }
        return amount;
    }

    void Game::convertSolidWorldToMaterial(const glm::vec3& center, float radius, uint32_t material)
    {
        if (!chunkManager) return;

        const float r2 = radius * radius;

        const int minCX = worldToChunk(center.x - radius);
        const int maxCX = worldToChunk(center.x + radius);
        const int minCY = worldToChunk(center.y - radius);
        const int maxCY = worldToChunk(center.y + radius);
        const int minCZ = worldToChunk(center.z - radius);
        const int maxCZ = worldToChunk(center.z + radius);

        std::vector<ChunkCoord> touched;
        touched.reserve(64);

        for (int cx = minCX; cx <= maxCX; ++cx)
            for (int cy = minCY; cy <= maxCY; ++cy)
                for (int cz = minCZ; cz <= maxCZ; ++cz)
                {
                    ChunkCoord cc{cx,cy,cz};
                    Chunk* chunk = chunkManager->getOrCreateChunk(cc);
                    if (!chunk || chunk->isCleared|| !chunk->voxelData) {
                        continue;
                    }
                    const glm::vec3 cmin = getChunkMin(cc);
                    bool any = false;

                    for (int vx = 0; vx <= CHUNK_SIZE; ++vx) {
                        const float wx = cmin.x + vx * VOXEL_SIZE;
                        const float dx = wx - center.x;
                        const float dx2 = dx * dx;

                        for (int vy = 0; vy <= CHUNK_SIZE; ++vy) {
                            const float wy = cmin.y + vy * VOXEL_SIZE;
                            const float dy = wy - center.y;
                            const float dy2 = dy * dy;
                            if (dx2 + dy2 > r2) continue;

                            for (int vz = 0; vz <= CHUNK_SIZE; ++vz) {
                                const float wz = cmin.z + vz * VOXEL_SIZE;
                                const float dz = wz - center.z;
                                const float d2 = dx2 + dy2 + dz * dz;
                                if (d2 > r2) continue;

                                Voxel& v = chunk->voxels(vx,vy,vz);

                                // only convert existing solid/active voxels
                                if (v.type > 0 && v.isSolid()) {
                                    v.material = material;
                                    any = true;
                                }
                                if(v.material==4)
                                {
                                    v.color= glm::vec3(0.7, 0.7, 0.0);
                                }
                                else if(v.material==5)
                                {
                                    v.color= glm::vec3(0.0, 0.0, 1.0);
                                }
                                else if(v.material==7)
                                {
                                    v.color= glm::vec3(1.0, 0.0, 0.0);
                                }
                                else if(v.material==8)
                                {
                                    v.color= glm::vec3(1.0, 0.6, 0.0);
                                }
                            }
                        }
                    }

                    if (any) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(cc);
                    }
                }

        for (const auto& c : touched) {
            markChunkModified(c);
        }
    }

    void Game::convertWorldToType(const glm::vec3& center,
                                  float radius,
                                  uint32_t type,
                                  float strength)
    {
        if (!chunkManager || radius <= 0.0f || strength <= 0.0f) return;

        const float r2 = radius * radius;

        const int minCX = worldToChunk(center.x - radius);
        const int maxCX = worldToChunk(center.x + radius);
        const int minCY = worldToChunk(center.y - radius);
        const int maxCY = worldToChunk(center.y + radius);
        const int minCZ = worldToChunk(center.z - radius);
        const int maxCZ = worldToChunk(center.z + radius);

        std::vector<ChunkCoord> touched;
        touched.reserve(64);

        for (int cx = minCX; cx <= maxCX; ++cx) {
            for (int cy = minCY; cy <= maxCY; ++cy) {
                for (int cz = minCZ; cz <= maxCZ; ++cz) {
                    ChunkCoord cc{cx, cy, cz};
                    Chunk* chunk = chunkManager->getOrCreateChunk(cc);
                    if (!chunk || !chunk->voxelData) {
                        continue;
                    }

                    const glm::vec3 cmin = getChunkMin(cc);
                    bool any = false;

                    for (int vx = 0; vx <= CHUNK_SIZE; ++vx) {
                        const float wx = cmin.x + vx * VOXEL_SIZE;
                        const float dx = wx - center.x;
                        const float dx2 = dx * dx;

                        for (int vy = 0; vy <= CHUNK_SIZE; ++vy) {
                            const float wy = cmin.y + vy * VOXEL_SIZE;
                            const float dy = wy - center.y;
                            const float dy2 = dy * dy;

                            if (dx2 + dy2 > r2) continue;

                            for (int vz = 0; vz <= CHUNK_SIZE; ++vz) {
                                const float wz = cmin.z + vz * VOXEL_SIZE;
                                const float dz = wz - center.z;
                                const float d2 = dx2 + dy2 + dz * dz;

                                if (d2 > r2) continue;

                                Voxel& v = chunk->voxels(vx,vy,vz);
                                v.type = static_cast<uint8_t>(type);

                                const float distance = glm::sqrt(d2);
                                const float falloff = glm::clamp(
                                        1.0f - distance / radius,
                                        0.0f,
                                        1.0f
                                );

                                if (v.type == 3) {
                                    // Fluid mesh is generated from fluidDensity.
                                    // Remove the solid field so this voxel is not rendered twice.
                                    v.density = -1.0f;
                                    v.fluidDensity = glm::max(
                                            v.fluidDensity,
                                            glm::max(0.01f, strength * falloff)
                                    );

                                    // Optional: uncomment if type 3 should always be water.
                                    // v.material = 5;

                                    chunk->hasFluid = true;
                                }
                                else if (v.type == 0) {
                                    // Empty voxel: remove from both mesh fields.
                                    v.density = -1.0f;
                                    v.fluidDensity = -1.0f;
                                }
                                else {
                                    // Other types are solid.
                                    v.density = glm::max(v.density, strength * falloff);
                                    v.fluidDensity = -1.0f;
                                }

                                any = true;

                                if(v.material==4)
                                {
                                    v.color= glm::vec3(0.7, 0.7, 0.0);
                                }
                                else if(v.material==5)
                                {
                                    v.color= glm::vec3(0.0, 0.0, 1.0);
                                }
                                else if(v.material==7)
                                {
                                    v.color= glm::vec3(1.0, 0.0, 0.0);
                                }
                                else if(v.material==8)
                                {
                                    v.color= glm::vec3(1.0, 0.6, 0.0);
                                }
                            }
                        }
                    }

                    if (any) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(cc);
                    }
                }
            }
        }

        for (const ChunkCoord& c : touched) {
            markChunkModified(c);
        }
    }

    void Game::convertSolidWorldToType(const glm::vec3& center,
                                       float radius,
                                       uint32_t type)
    {
        if (!chunkManager || radius <= 0.0f) return;

        const float r2 = radius * radius;

        const int minCX = worldToChunk(center.x - radius);
        const int maxCX = worldToChunk(center.x + radius);
        const int minCY = worldToChunk(center.y - radius);
        const int maxCY = worldToChunk(center.y + radius);
        const int minCZ = worldToChunk(center.z - radius);
        const int maxCZ = worldToChunk(center.z + radius);

        std::vector<ChunkCoord> touched;
        touched.reserve(64);

        for (int cx = minCX; cx <= maxCX; ++cx) {
            for (int cy = minCY; cy <= maxCY; ++cy) {
                for (int cz = minCZ; cz <= maxCZ; ++cz) {
                    ChunkCoord cc{cx, cy, cz};
                    Chunk* chunk = chunkManager->getOrCreateChunk(cc);
                    if (!chunk ||chunk->isCleared|| !chunk->voxelData) {
                        continue;
                    }

                    const glm::vec3 cmin = getChunkMin(cc);
                    bool any = false;

                    for (int vx = 0; vx <= CHUNK_SIZE; ++vx) {
                        const float wx = cmin.x + vx * VOXEL_SIZE;
                        const float dx = wx - center.x;
                        const float dx2 = dx * dx;

                        for (int vy = 0; vy <= CHUNK_SIZE; ++vy) {
                            const float wy = cmin.y + vy * VOXEL_SIZE;
                            const float dy = wy - center.y;
                            const float dy2 = dy * dy;

                            if (dx2 + dy2 > r2) continue;

                            for (int vz = 0; vz <= CHUNK_SIZE; ++vz) {
                                const float wz = cmin.z + vz * VOXEL_SIZE;
                                const float dz = wz - center.z;
                                const float d2 = dx2 + dy2 + dz * dz;

                                if (d2 > r2) continue;

                                Voxel& v = chunk->voxels(vx,vy,vz);
                                if (!v.isSolid()) continue;

                                v.type = static_cast<uint8_t>(type);

                                if (v.type == 3) {
                                    // Solid -> fluid conversion.
                                    v.density = -1.0f;
                                    v.fluidDensity = 1.0f;

                                    // Optional: uncomment if converted fluid is always water.
                                    // v.material = 5;

                                    chunk->hasFluid = true;
                                }
                                else if (v.type == 0) {
                                    // Solid -> empty conversion.
                                    v.density = -1.0f;
                                    v.fluidDensity = -1.0f;
                                }
                                else {
                                    // Solid -> a different solid type.
                                    v.fluidDensity = -1.0f;
                                }

                                if(v.material==4)
                                {
                                    v.color= glm::vec3(0.7, 0.7, 0.0);
                                }
                                else if(v.material==5)
                                {
                                    v.color= glm::vec3(0.0, 0.0, 1.0);
                                }
                                else if(v.material==7)
                                {
                                    v.color= glm::vec3(1.0, 0.0, 0.0);
                                }
                                else if(v.material==8)
                                {
                                    v.color= glm::vec3(1.0, 0.6, 0.0);
                                }

                                any = true;
                            }
                        }
                    }

                    if (any) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(cc);
                    }
                }
            }
        }

        for (const ChunkCoord& c : touched) {
            markChunkModified(c);
        }
    }

    void Game::convertEmptyWorldToType(const glm::vec3& center,
                                       float radius,
                                       uint32_t type)
    {
        if (!chunkManager || radius <= 0.0f) return;

        const float r2 = radius * radius;

        const int minCX = worldToChunk(center.x - radius);
        const int maxCX = worldToChunk(center.x + radius);
        const int minCY = worldToChunk(center.y - radius);
        const int maxCY = worldToChunk(center.y + radius);
        const int minCZ = worldToChunk(center.z - radius);
        const int maxCZ = worldToChunk(center.z + radius);

        std::vector<ChunkCoord> touched;
        touched.reserve(64);

        for (int cx = minCX; cx <= maxCX; ++cx) {
            for (int cy = minCY; cy <= maxCY; ++cy) {
                for (int cz = minCZ; cz <= maxCZ; ++cz) {
                    ChunkCoord cc{cx, cy, cz};
                    Chunk* chunk = chunkManager->getOrCreateChunk(cc);
                    if (!chunk || !chunk->voxelData) {
                        continue;
                    }

                    const glm::vec3 cmin = getChunkMin(cc);
                    bool any = false;

                    for (int vx = 0; vx <= CHUNK_SIZE; ++vx) {
                        const float wx = cmin.x + vx * VOXEL_SIZE;
                        const float dx = wx - center.x;
                        const float dx2 = dx * dx;

                        for (int vy = 0; vy <= CHUNK_SIZE; ++vy) {
                            const float wy = cmin.y + vy * VOXEL_SIZE;
                            const float dy = wy - center.y;
                            const float dy2 = dy * dy;

                            if (dx2 + dy2 > r2) continue;

                            for (int vz = 0; vz <= CHUNK_SIZE; ++vz) {
                                const float wz = cmin.z + vz * VOXEL_SIZE;
                                const float dz = wz - center.z;
                                const float d2 = dx2 + dy2 + dz * dz;

                                if (d2 > r2) continue;

                                Voxel& v = chunk->voxels(vx,vy,vz);
                                if (v.isSolid()) continue;

                                v.type = static_cast<uint8_t>(type);

                                if (v.type == 3) {
                                    // Solid -> fluid conversion.
                                    v.density = -1.0f;
                                    v.fluidDensity = 1.0f;
                                    chunk->hasFluid = true;
                                    v.color = sampleFluidColorAtWorld(center);
                                }
                                else {
                                    v.density=1.0f;
                                    v.fluidDensity = -1.0f;
                                }

                                any = true;
                            }
                        }
                    }

                    if (any) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(cc);
                    }
                }
            }
        }

        for (const ChunkCoord& c : touched) {
            markChunkModified(c);
        }
    }

    void Game::convertEmptyWorldToMaterial(const glm::vec3& center, float radius, uint32_t material)
    {
        if (!chunkManager) return;

        const float r2 = radius * radius;

        const int minCX = worldToChunk(center.x - radius);
        const int maxCX = worldToChunk(center.x + radius);
        const int minCY = worldToChunk(center.y - radius);
        const int maxCY = worldToChunk(center.y + radius);
        const int minCZ = worldToChunk(center.z - radius);
        const int maxCZ = worldToChunk(center.z + radius);

        std::vector<ChunkCoord> touched;
        touched.reserve(64);

        for (int cx = minCX; cx <= maxCX; ++cx)
            for (int cy = minCY; cy <= maxCY; ++cy)
                for (int cz = minCZ; cz <= maxCZ; ++cz)
                {
                    ChunkCoord cc{cx,cy,cz};
                    Chunk* chunk = chunkManager->getOrCreateChunk(cc);
                    if (!chunk || !chunk->voxelData) {
                        continue;
                    }

                    const glm::vec3 cmin = getChunkMin(cc);
                    bool any = false;

                    for (int vx = 0; vx <= CHUNK_SIZE; ++vx) {
                        const float wx = cmin.x + vx * VOXEL_SIZE;
                        const float dx = wx - center.x;
                        const float dx2 = dx * dx;

                        for (int vy = 0; vy <= CHUNK_SIZE; ++vy) {
                            const float wy = cmin.y + vy * VOXEL_SIZE;
                            const float dy = wy - center.y;
                            const float dy2 = dy * dy;
                            if (dx2 + dy2 > r2) continue;

                            for (int vz = 0; vz <= CHUNK_SIZE; ++vz) {
                                const float wz = cmin.z + vz * VOXEL_SIZE;
                                const float dz = wz - center.z;
                                const float d2 = dx2 + dy2 + dz * dz;
                                if (d2 > r2) continue;

                                Voxel& v = chunk->voxels(vx,vy,vz);

                                // only convert existing solid/active voxels
                                if (v.type == 0 && !v.isSolid()) {
                                    v.material = material;
                                    any = true;
                                }
                            }
                        }
                    }

                    if (any) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(cc);
                    }
                }

        for (const auto& c : touched) {
            markChunkModified(c);
        }
    }

    int Game::mineSolidWorld(const glm::vec3& center, float radius)
    {
        if (!chunkManager) return 0;

        const float r2 = radius * radius;

        const int minCX = worldToChunk(center.x - radius);
        const int maxCX = worldToChunk(center.x + radius);
        const int minCY = worldToChunk(center.y - radius);
        const int maxCY = worldToChunk(center.y + radius);
        const int minCZ = worldToChunk(center.z - radius);
        const int maxCZ = worldToChunk(center.z + radius);

        int collected = 0;

        std::vector<ChunkCoord> touched;
        touched.reserve(64);

        for (int cx = minCX; cx <= maxCX; ++cx)
            for (int cy = minCY; cy <= maxCY; ++cy)
                for (int cz = minCZ; cz <= maxCZ; ++cz)
                {
                    ChunkCoord cc{cx,cy,cz};
                    Chunk* chunk = chunkManager->getOrCreateChunk(cc);
                    if (!chunk || chunk->isCleared || !chunk->voxelData) {
                        continue;
                    }

                    const glm::vec3 cmin = getChunkMin(cc);
                    bool any = false;

                    for (int vx = 0; vx <= CHUNK_SIZE; ++vx) {
                        const float wx = cmin.x + vx * VOXEL_SIZE;
                        const float dx = wx - center.x;
                        const float dx2 = dx * dx;

                        for (int vy = 0; vy <= CHUNK_SIZE; ++vy) {
                            const float wy = cmin.y + vy * VOXEL_SIZE;
                            const float dy = wy - center.y;
                            const float dy2 = dy * dy;
                            if (dx2 + dy2 > r2) continue;

                            for (int vz = 0; vz <= CHUNK_SIZE; ++vz) {
                                const float wz = cmin.z + vz * VOXEL_SIZE;
                                const float dz = wz - center.z;
                                const float d2 = dx2 + dy2 + dz * dz;
                                if (d2 > r2) continue;

                                Voxel& v = chunk->voxels(vx,vy,vz);

                                if (v.isSolid()) {
                                    v.type = static_cast<uint8_t>(0.0f);
                                    if (v.type == 0) {
                                        v.density = glm::min(v.density, -1.0f);
                                    }
                                    any = true;
                                    if(v.material==waveManager.materialToMine)
                                    {
                                        collected++;
                                    }
                                    int page = 0;
                                    if(v.material==6u)
                                    {
                                        page = 3;
                                    }
                                    else if(v.type==3u||v.material==5u)
                                    {
                                        page = 1;
                                    } else if(v.material==7u||v.material==8u)
                                    {
                                        page = 5;
                                    }
                                    else if(v.material==9u||v.type==2u)
                                    {
                                        page = 0;
                                    }
                                    else if(v.material==4u||v.material==3u)
                                    {
                                        page = 2;
                                    }
                                    else
                                    {
                                        page = 4;
                                    }
                                    skillTree.SetPage(page);
                                    skillTree.AddXP(0.05f);
                                }
                            }
                        }
                    }

                    if (any) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(cc);
                    }
                }

        for (const auto& c : touched) {
            markChunkModified(c);
        }
        return collected;
    }

    void Game::applyDisplaySettings()
    {
        GLFWwindow* win = getWindow();
        if (!win) return;

        const auto& res = commonResolutions[std::clamp(
                settings.resolutionIndex, 0, (int)commonResolutions.size() - 1)];

        GLFWmonitor* primary = glfwGetPrimaryMonitor();
        const GLFWvidmode* vm = glfwGetVideoMode(primary);

        switch (settings.displayMode)
        {
            case DisplayMode::Fullscreen:
                glfwSetWindowAttrib(win, GLFW_DECORATED, GLFW_TRUE);
                glfwSetWindowMonitor(win, primary, 0, 0, res.w, res.h, vm ? vm->refreshRate : GLFW_DONT_CARE);
                break;

            case DisplayMode::Windowed:
                glfwSetWindowMonitor(win, nullptr, 100, 100, res.w, res.h, GLFW_DONT_CARE);
                glfwSetWindowAttrib(win, GLFW_DECORATED, GLFW_TRUE);
                break;

            case DisplayMode::Borderless:
                // Borderless window at monitor native size
                glfwSetWindowMonitor(win, nullptr, 0, 0, vm->width, vm->height, GLFW_DONT_CARE);
                glfwSetWindowAttrib(win, GLFW_DECORATED, GLFW_FALSE);
                break;
        }

        initPostFBO();
        initFluidFBO();
        initCompositeFBO();
        initPostProcessBuffers();
    }

    int Game::findBestResolutionIndexForMonitor(GLFWmonitor* monitor) const
    {
        if (commonResolutions.empty()) return 0;
        if (!monitor) monitor = glfwGetPrimaryMonitor();
        if (!monitor) return 0;

        const GLFWvidmode* vm = glfwGetVideoMode(monitor);
        if (!vm) return 0;

        const int targetW = vm->width;
        const int targetH = vm->height;
        const float targetAspect = (targetH > 0) ? (float)targetW / (float)targetH : 16.0f / 9.0f;

        int bestIdx = 0;
        long long bestScore = std::numeric_limits<long long>::max();

        for (int i = 0; i < (int)commonResolutions.size(); ++i) {
            const auto& r = commonResolutions[i];

            const int dw = r.w - targetW;
            const int dh = r.h - targetH;
            const long long pixelDelta = 1LL * dw * dw + 1LL * dh * dh;

            const float aspect = (r.h > 0) ? (float)r.w / (float)r.h : targetAspect;
            const float aspectDiff = std::abs(aspect - targetAspect);

            // Weight aspect mismatch strongly so ultrawide chooses ultrawide entries
            const long long aspectPenalty = (long long)(aspectDiff * 1000000.0f);

            const long long score = pixelDelta + aspectPenalty;
            if (score < bestScore) {
                bestScore = score;
                bestIdx = i;
            }
        }

        return bestIdx;
    }

    void Game::pickResolutionFromNativeMonitor(bool applyNow)
    {
        GLFWmonitor* monitor = glfwGetPrimaryMonitor();
        settings.resolutionIndex = findBestResolutionIndexForMonitor(monitor);

        if (applyNow) {
            applyDisplaySettings();
        }
    }

    void Game::applyAudioSettings()
    {
        g_SoundManager.setSFXVolume(settings.sfxVolume);
        g_SoundManager.setMusicVolume(settings.musicVolume);
        g_SoundManager.setMasterVolume(settings.masterVolume);
    }

    void Game::updatePlayerAudio() {
        g_SoundManager.set3dListenerPosition(cameraPos);

        // Update listener parameters (position, velocity, forward, up)
        g_SoundManager.set3dListenerParameters(
                cameraPos,
                characterController->getVelocity(),
                getCameraFront(),
                getCameraUp()
        );

        // Update 3D audio
        g_SoundManager.update3dAudio();
    }

    void Game::applyMaterial9BurnAlongSegment(const glm::vec3& from, const glm::vec3& to, float radius)
    {
        if (!chunkManager) return;

        glm::vec3 d = to - from;
        float len = glm::length(d);
        if (len < 1e-4f) {
            convertSolidWorldToType(from, radius, 0);
            return;
        }

        glm::vec3 dir = d / len;

        // step <= half voxel for contiguous burn tunnel
        const float step = glm::max(VOXEL_SIZE * 0.5f, radius * 0.35f);
        int n = glm::max(1, (int)std::ceil(len / step));

        for (int i = 0; i <= n; ++i) {
            float t = (float)i / (float)n;
            glm::vec3 p = from + dir * (len * t);
            convertSolidWorldToType(p, radius, 0);
        }
    }

    bool Game::isPointInsideFluid(const glm::vec3& worldPos) const
    {
        return sampleFluidDensityAtWorld(worldPos) >= 0.0f;
    }

    void Game::initFluidFBO()
    {
        if (fluidFBO) {
            glDeleteFramebuffers(1, &fluidFBO);
            glDeleteTextures(1, &fluidColorTex);
            glDeleteTextures(1, &fluidDepthTex);
            glDeleteTextures(1, &fluidThicknessTex);
            fluidFBO = fluidColorTex = fluidDepthTex = fluidThicknessTex = 0;
        }

        glGenFramebuffers(1, &fluidFBO);
        glBindFramebuffer(GL_FRAMEBUFFER, fluidFBO);

        glGenTextures(1, &fluidColorTex);
        glBindTexture(GL_TEXTURE_2D, fluidColorTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, windowWidth, windowHeight, 0, GL_RGBA, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fluidColorTex, 0);

        glGenTextures(1, &fluidThicknessTex);
        glBindTexture(GL_TEXTURE_2D, fluidThicknessTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R16F, windowWidth, windowHeight, 0, GL_RED, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, fluidThicknessTex, 0);

        glGenTextures(1, &fluidDepthTex);
        glBindTexture(GL_TEXTURE_2D, fluidDepthTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, windowWidth, windowHeight, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, fluidDepthTex, 0);

        GLenum bufs[] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
        glDrawBuffers(2, bufs);

        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            std::cerr << "fluidFBO incomplete!\n";
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    glm::vec3 Game::sampleFluidColorAtWorld(const glm::vec3& worldPos) const
    {
        const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
        int cx = (int)std::floor(worldPos.x / chunkWorldSize);
        int cy = (int)std::floor(worldPos.y / chunkWorldSize);
        int cz = (int)std::floor(worldPos.z / chunkWorldSize);

        Chunk* chunk = chunkManager->getChunk({cx, cy, cz});
        if (!chunk || chunk->isCleared || !chunk->voxelData) {
            return glm::vec3(0.1f, 0.3f, 0.8f);
        }

        glm::vec3 chunkMin = getChunkMin({cx,cy,cz});
        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;

        int ix = glm::clamp((int)std::round(local.x), 0, CHUNK_SIZE);
        int iy = glm::clamp((int)std::round(local.y), 0, CHUNK_SIZE);
        int iz = glm::clamp((int)std::round(local.z), 0, CHUNK_SIZE);

        const Voxel& v = chunk->voxels(ix,iy,iz);
        return v.hasFluid() ? v.color : glm::vec3(0.1f, 0.3f, 0.8f);
    }

    void Game::initCompositeFBO() {
        if (compositeFBO) {
            glDeleteFramebuffers(1, &compositeFBO);
            glDeleteTextures(1, &compositeColorTex);
        }

        glGenFramebuffers(1, &compositeFBO);
        glBindFramebuffer(GL_FRAMEBUFFER, compositeFBO);

        glGenTextures(1, &compositeColorTex);
        glBindTexture(GL_TEXTURE_2D, compositeColorTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, windowWidth, windowHeight, 0, GL_RGBA, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, compositeColorTex, 0);

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
    void Game::renderTextureToScreen(GLuint textureID)
    {
        static Shader* screenShader = nullptr;
        if (!screenShader) {
            screenShader = new Shader(
                    "shaders/post_fullscreen.vert",
                    "shaders/screen_quad.frag"
            );
        }

        screenShader->use();
        screenShader->setInt("uTexture", 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, textureID);

        glBindVertexArray(postVAO);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindVertexArray(0);
    }

    const char* Game::materialToString(uint32_t material, uint8_t type)
    {
        if(type==1) {
            switch (material) {
                case 0:
                    return "Stone";
                case 1:
                    return "Earth";
                case 2:
                    return "Sand";
                case 3:
                    return "Shatterstone";
                case 4:
                    return "Metal";
                case 5:
                    return "Ice";
                case 6:
                    return "Crystal";
                case 7:
                    return "Flesh";
                case 8:
                    return "Eye";
                case 9:
                    return "Magma";
                default:
                    return "Unknown";
            }
        } else if(type==2)
        {
            switch (material) {
                case 0:
                    return "Cement";
                case 1:
                    return "Mud";
                case 2:
                    return "Quicksand";
                case 3:
                    return "Splinter Gel";
                case 4:
                    return "Molten Metal";
                case 5:
                    return "Water";
                case 6:
                    return "Liquid Crystal";
                case 7:
                    return "Blood";
                case 8:
                    return "Eye";
                case 9:
                    return "Magma";
                default:
                    return "Unknown";
            }
        }
        return "Empty";
    }

    void Game::onEnemyDamage(gl3::VoxelPhysicsBody *body, float damage) {

    }

    SkillTreeUI Game::getSkillTree() {
        return skillTree;
    }

    void Game::renderWorldBorder(const glm::mat4 &projectionView, const glm::vec3 &playerPos) {
        const float fadeDistance = 450.0f;
        const float chunkWorld = CHUNK_SIZE * VOXEL_SIZE;
        const glm::vec3 worldMin(-chunkManager->radius() * chunkWorld);
        const glm::vec3 worldMax((chunkManager->radius() + 1) * chunkWorld);

        const glm::vec3 toEdge = glm::min(playerPos - worldMin, worldMax - playerPos);
        if (glm::min(toEdge.x, glm::min(toEdge.y, toEdge.z)) > fadeDistance) return;

        static Shader shader(resolveAssetPath("shaders/world_border.vert"),
                             resolveAssetPath("shaders/world_border.frag"));
        static GLuint vao = 0;
        if (vao == 0) glGenVertexArrays(1, &vao);

        const GLboolean blendWasOn = glIsEnabled(GL_BLEND);
        const GLboolean cullWasOn = glIsEnabled(GL_CULL_FACE);
        GLboolean depthMask = GL_TRUE;
        glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_CULL_FACE);
        glDepthMask(GL_FALSE);

        shader.use();
        GLint program = 0;
        glGetIntegerv(GL_CURRENT_PROGRAM, &program);

        glUniformMatrix4fv(glGetUniformLocation(program, "uProjectionView"), 1, GL_FALSE, glm::value_ptr(projectionView));
        glUniform3fv(glGetUniformLocation(program, "uWorldMin"), 1, glm::value_ptr(worldMin));
        glUniform3fv(glGetUniformLocation(program, "uWorldMax"), 1, glm::value_ptr(worldMax));
        glUniform3fv(glGetUniformLocation(program, "uPlayerPos"), 1, glm::value_ptr(playerPos));
        glUniform3f(glGetUniformLocation(program, "uColor"), 1.0f, 0.05f, 0.05f);
        glUniform1f(glGetUniformLocation(program, "uFadeDistance"), fadeDistance);
        glUniform1f(glGetUniformLocation(program, "uGridSpacing"), 4.0f * VOXEL_SIZE);
        glUniform1f(glGetUniformLocation(program, "uLineWidth"), 1.5f);
        glUniform1f(glGetUniformLocation(program, "uLineAlpha"), 0.7f);
        glUniform1f(glGetUniformLocation(program, "uFillAlpha"), 0.06f);

        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 36);
        glBindVertexArray(0);

        glDepthMask(depthMask);
        if (!blendWasOn) glDisable(GL_BLEND);
        if (cullWasOn) glEnable(GL_CULL_FACE);
    }
}
