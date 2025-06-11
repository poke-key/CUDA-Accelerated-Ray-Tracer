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

// External declarations for OBJ data (defined in obj_loader.cu)
extern std::vector<Triangle> triangles;
extern std::vector<Triangle> original_triangles;
extern vec3 model_center;
extern float model_scale;

// Function prototype from obj_loader.cu
void load_obj(const std::string &filename);
#include "camera.cu"


// Persistent device memory pointers

// Rendering mode
bool ray_tracing_mode = true;

// NOTE: ray_trace_kernel moved to cudakernels.cu
// NOTE: load_obj moved to obj_loader.cu

void draw_line(std::vector<uint32_t> &pixels, int width, int height,
               int x0, int y0, int x1, int y1, uint32_t color)
{
    // Same line drawing as main2.cu
    int dx = abs(x1 - x0);
    int dy = abs(y1 - y0);
    int sx = x0 < x1 ? 1 : -1;
    int sy = y0 < y1 ? 1 : -1;
    int err = dx - dy;

    while (true)
    {
        if (x0 >= 0 && x0 < width && y0 >= 0 && y0 < height)
        {
            pixels[y0 * width + x0] = color;
        }

        if (x0 == x1 && y0 == y1)
            break;

        int e2 = 2 * err;
        if (e2 > -dy)
        {
            err -= dy;
            x0 += sx;
        }
        if (e2 < dx)
        {
            err += dx;
            y0 += sy;
        }
    }
}

void apply_rotation_to_triangles()
{
    // Apply rotation to triangles for ray tracing
    float cx = cosf(rotation_x), sx = sinf(rotation_x);
    float cy = cosf(rotation_y), sy = sinf(rotation_y);

    float rotation_matrix[16] = {
        cy, 0, sy, 0,
        sx * sy, cx, -sx * cy, 0,
        -cx * sy, sx, cx * cy, 0,
        0, 0, 0, 1};

    // Reset triangles to original and apply rotation
    triangles = original_triangles;

    for (auto &tri : triangles)
    {
        for (int i = 0; i < 3; i++)
        {
            tri.v[i] = matrix_multiply(rotation_matrix, tri.v[i]);
        }
        // Recalculate normal after rotation
        vec3 edge1 = tri.v[1] - tri.v[0];
        vec3 edge2 = tri.v[2] - tri.v[0];
        tri.normal = edge1.cross(edge2).normalize();
    }
}

void render_ray_traced(std::vector<uint32_t> &pixels, int width, int height)
{
    if (triangles.empty())
    {
        std::fill(pixels.begin(), pixels.end(), 0xFFFFFFFF); // White background
        return;
    }

    // Apply current rotation to triangles
    apply_rotation_to_triangles();

    // Update camera constants
    update_transformation_matrices();

    // Allocate device memory for triangles if needed
    if (!d_triangles || current_allocated < triangles.size())
    {
        if (d_triangles)
            CUDA_CHECK(cudaFree(d_triangles));

        CUDA_CHECK(cudaMalloc(&d_triangles, triangles.size() * sizeof(Triangle)));
        current_allocated = triangles.size();
        std::cout << "Allocated GPU memory for " << triangles.size() << " triangles\n";
    }

    // Allocate device memory for pixels
    if (!d_pixels)
    {
        CUDA_CHECK(cudaMalloc(&d_pixels, width * height * sizeof(uint32_t)));
    }

    // Copy transformed triangles to device
    CUDA_CHECK(cudaMemcpy(d_triangles, triangles.data(), triangles.size() * sizeof(Triangle), cudaMemcpyHostToDevice));

    // Launch ray tracing kernel with optimal block size
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);

    ray_trace_kernel<<<gridSize, blockSize>>>(d_pixels, width, height, d_triangles, triangles.size());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Check for kernel errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA ray tracing error: %s\n", cudaGetErrorString(err));
    }

    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(pixels.data(), d_pixels, width * height * sizeof(uint32_t), cudaMemcpyDeviceToHost));
}

// Project 3D point to 2D screen coordinates with proper 3D pipeline (same as main2.cu)
bool project_point(const vec3 &world_pos, int width, int height, int &x, int &y)
{
    // Apply rotation
    float rotation_matrix[16];
    float cx = cosf(rotation_x), sx = sinf(rotation_x);
    float cy = cosf(rotation_y), sy = sinf(rotation_y);

    rotation_matrix[0] = cy;
    rotation_matrix[4] = 0;
    rotation_matrix[8] = sy;
    rotation_matrix[12] = 0;
    rotation_matrix[1] = sx * sy;
    rotation_matrix[5] = cx;
    rotation_matrix[9] = -sx * cy;
    rotation_matrix[13] = 0;
    rotation_matrix[2] = -cx * sy;
    rotation_matrix[6] = sx;
    rotation_matrix[10] = cx * cy;
    rotation_matrix[14] = 0;
    rotation_matrix[3] = 0;
    rotation_matrix[7] = 0;
    rotation_matrix[11] = 0;
    rotation_matrix[15] = 1;

    vec3 rotated = matrix_multiply(rotation_matrix, world_pos);

    vec3 zoom_position = camera.position * zoom;

    // Apply view transformation
    vec3 forward = (camera.target - zoom_position).normalize();
    vec3 right = vec3(forward.y * camera.up.z - forward.z * camera.up.y,
                      forward.z * camera.up.x - forward.x * camera.up.z,
                      forward.x * camera.up.y - forward.y * camera.up.x)
                     .normalize();
    vec3 up = vec3(right.y * forward.z - right.z * forward.y,
                   right.z * forward.x - right.x * forward.z,
                   right.x * forward.y - right.y * forward.x);

    float view_matrix[16];
    view_matrix[0] = right.x;
    view_matrix[4] = right.y;
    view_matrix[8] = right.z;
    view_matrix[12] = -(right.x * zoom_position.x + right.y * zoom_position.y + right.z * zoom_position.z);
    view_matrix[13] = -(up.x * zoom_position.x + up.y * zoom_position.y + up.z * zoom_position.z);
    view_matrix[14] = forward.x * zoom_position.x + forward.y * zoom_position.y + forward.z * zoom_position.z;
    view_matrix[1] = up.x;
    view_matrix[5] = up.y;
    view_matrix[9] = up.z;
    view_matrix[2] = -forward.x;
    view_matrix[6] = -forward.y;
    view_matrix[10] = -forward.z;
    view_matrix[3] = 0;
    view_matrix[7] = 0;
    view_matrix[11] = 0;
    view_matrix[15] = 1;

    vec3 view_pos = matrix_multiply(view_matrix, rotated);

    // Apply projection
    float f = 1.0f / tanf(camera.fov * 0.5f * (float)M_PI / 180.0f);
    float range = camera.far_plane - camera.near_plane;

    float proj_matrix[16];
    proj_matrix[0] = f / camera.aspect;
    proj_matrix[4] = 0;
    proj_matrix[8] = 0;
    proj_matrix[12] = 0;
    proj_matrix[1] = 0;
    proj_matrix[5] = f;
    proj_matrix[9] = 0;
    proj_matrix[13] = 0;
    proj_matrix[2] = 0;
    proj_matrix[6] = 0;
    proj_matrix[10] = -(camera.far_plane + camera.near_plane) / range;
    proj_matrix[14] = -2 * camera.far_plane * camera.near_plane / range;
    proj_matrix[3] = 0;
    proj_matrix[7] = 0;
    proj_matrix[11] = -1;
    proj_matrix[15] = 0;

    vec3 clip_pos = matrix_multiply(proj_matrix, view_pos);

    // Check if behind camera
    if (clip_pos.z < -1.0f || clip_pos.z > 1.0f)
        return false;

    // Convert to screen coordinates
    x = static_cast<int>((clip_pos.x + 1.0f) * 0.5f * width);
    y = static_cast<int>((1.0f - clip_pos.y) * 0.5f * height);

    return (x >= -100 && x < width + 100 && y >= -100 && y < height + 100);
}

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