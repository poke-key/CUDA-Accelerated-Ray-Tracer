#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <functional>

#include <SDL.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include "geometry.cu"
#include "cudakernels.cu"
#include "utils.cu"
#include "obj_loader.cu"
#include "camera.cu"
#include "renderer.cu"

// External declarations for OBJ data (defined in obj_loader.cu)
extern std::vector<Triangle> triangles;
extern std::vector<Triangle> original_triangles;
extern vec3 model_center;
extern float model_scale;

// External declarations for CUDA globals (defined in renderer.cu)
extern Triangle *d_triangles;
extern uint32_t *d_pixels;
extern size_t current_allocated;

// Function prototypes from obj_loader.cu
void load_obj(const std::string &filename);

// Function prototypes from renderer.cu
void render_ray_traced(std::vector<uint32_t> &pixels, int width, int height);
bool project_point(const vec3 &world_pos, int width, int height, int &x, int &y);
void draw_line(std::vector<uint32_t> &pixels, int width, int height,
               int x0, int y0, int x1, int y1, uint32_t color);
void apply_rotation_to_triangles();

// Global variables (used by renderer.cu)
// float rotation_x = 0.0f;
// float rotation_y = 0.0f;
// float zoom = 1.0f;

// Rendering mode
bool ray_tracing_mode = true;

// NOTE: ray_trace_kernel moved to cudakernels.cu
// NOTE: load_obj moved to obj_loader.cu
// NOTE: render_ray_traced, project_point, draw_line, apply_rotation_to_triangles moved to renderer.cu

// Main function
int main(int argc, char *argv[])
{
    // Parse command line arguments
    std::string filename = "scene.obj"; // Default filename
    if (argc > 1)
    {
        filename = argv[1];
    }

    // Initialize SDL
    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        std::cerr << "SDL could not initialize! SDL_Error: " << SDL_GetError() << std::endl;
        return -1;
    }

    const int SCREEN_WIDTH = 800;
    const int SCREEN_HEIGHT = 600;
    const float ROTATE_STEP = 0.05f;

    // Create window
    SDL_Window *window = SDL_CreateWindow("CUDA Ray Tracer - Press R to toggle Ray Tracing",
                                          SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                          SCREEN_WIDTH, SCREEN_HEIGHT, SDL_WINDOW_SHOWN);
    if (window == nullptr)
    {
        std::cerr << "Window could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        SDL_Quit();
        return -1;
    }

    // Create renderer
    SDL_Renderer *renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
    if (renderer == nullptr)
    {
        std::cerr << "Renderer could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    // Create texture for pixel buffer
    SDL_Texture *texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888,
                                             SDL_TEXTUREACCESS_STREAMING, SCREEN_WIDTH, SCREEN_HEIGHT);
    if (texture == nullptr)
    {
        std::cerr << "Texture could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    // Initialize CUDA
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "Using GPU: " << prop.name << std::endl;

    // Load OBJ file
    try
    {
        load_obj(filename);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error loading OBJ file: " << e.what() << std::endl;
        cleanup_gpu_memory();
        SDL_DestroyTexture(texture);
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    // Pixel buffer
    std::vector<uint32_t> pixels(SCREEN_WIDTH * SCREEN_HEIGHT);

    // Main loop
    bool quit = false;
    SDL_Event e;

    std::cout << "Controls:\n";
    std::cout << "  Arrow keys: Rotate model\n";
    std::cout << "  W/S: Zoom Out/In\n";
    std::cout << "  R: Toggle ray tracing mode\n";
    std::cout << "  ESC: Exit\n";
    std::cout << "Current mode: " << (ray_tracing_mode ? "Ray Tracing" : "Wireframe") << std::endl;

    auto last_time = std::chrono::high_resolution_clock::now();
    int frame_count = 0;

    while (!quit)
    {
        // Handle events
        while (SDL_PollEvent(&e) != 0)
        {
            if (e.type == SDL_QUIT)
            {
                quit = true;
            }
            else if (e.type == SDL_KEYDOWN)
            {
                switch (e.key.keysym.sym)
                {
                case SDLK_ESCAPE:
                    quit = true;
                    break;
                // case SDLK_r:
                //     ray_tracing_mode = !ray_tracing_mode;
                //     std::cout << "Switched to " << (ray_tracing_mode ? "Ray Tracing" : "Wireframe") << " mode" << std::endl;
                //     break;
                case SDLK_LEFT:
                    rotation_y -= ROTATE_STEP;
                    break;
                case SDLK_RIGHT:
                    rotation_y += ROTATE_STEP;
                    break;
                case SDLK_UP:
                    rotation_x -= ROTATE_STEP;
                    break;
                case SDLK_DOWN:
                    rotation_x += ROTATE_STEP;
                    break;
                case SDLK_w:
                    zoom = std::min(3.0f, zoom + 0.1f);
                    break;
                case SDLK_s:
                    zoom = std::max(0.1f, zoom - 0.1f);
                    break;
                }

                // Clamp rotation_x to prevent flipping
                rotation_x = std::max(-1.5f, std::min(1.5f, rotation_x));
            }
        }

        // Render
        auto render_start = std::chrono::high_resolution_clock::now();

        render_ray_traced(pixels, SCREEN_WIDTH, SCREEN_HEIGHT);

        auto render_end = std::chrono::high_resolution_clock::now();

        // Update texture
        void *texture_pixels;
        int pitch;
        if (SDL_LockTexture(texture, nullptr, &texture_pixels, &pitch) == 0)
        {
            std::memcpy(texture_pixels, pixels.data(), pixels.size() * sizeof(uint32_t));
            SDL_UnlockTexture(texture);
        }

        // Clear and render
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);
        SDL_RenderCopy(renderer, texture, nullptr, nullptr);
        SDL_RenderPresent(renderer);

        // Calculate and display FPS
        frame_count++;
        auto current_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(current_time - last_time);

        if (duration.count() >= 10000) // Every 10 seconds
        {
            auto render_time = std::chrono::duration_cast<std::chrono::microseconds>(render_end - render_start);
            double fps = frame_count * 1000.0 / duration.count();
            std::cout << "FPS: " << fps << " | Render time: " << render_time.count() / 1000.0 << "ms | Mode: "
                      << (ray_tracing_mode ? "Ray Tracing" : "Wireframe") << std::endl;

            frame_count = 0;
            last_time = current_time;
        }
    }

    // Cleanup
    cleanup_gpu_memory();
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}