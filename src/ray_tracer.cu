// ray_tracer.cu
// Week 6 skeleton: OBJ loading + basic CUDA + SDL framework

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"
#include <cuda_runtime.h>
#include <SDL.h>
#include <vector>
#include <iostream>

// screen dimensions
constexpr int WIDTH  = 800;
constexpr int HEIGHT = 600;

// simple 3D vector
struct Vec3 { float x, y, z; };

// CUDA kernel to clear the framebuffer with a solid color
__global__ void clear_kernel(uchar4* framebuffer) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= WIDTH || y >= HEIGHT) return;
    int idx = y * WIDTH + x;
    framebuffer[idx] = make_uchar4(30, 144, 255, 255); // DodgerBlue
}

// Host function to load an OBJ file using TinyOBJLoader
void loadOBJ(const char* filename, std::vector<Vec3>& vertices, std::vector<int>& indices) {
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn, err;

    if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, filename)) {
        std::cerr << "Error loading OBJ: " << warn << err << std::endl;
        exit(1);
    }

    // Flatten loaded data into our buffers
    for (const auto& shape : shapes) {
        for (const auto& idx : shape.mesh.indices) {
            vertices.push_back({
                attrib.vertices[3*idx.vertex_index+0],
                attrib.vertices[3*idx.vertex_index+1],
                attrib.vertices[3*idx.vertex_index+2]
            });
            indices.push_back(indices.size());
        }
    }
}

int main(int argc, char** argv) {
    // Initialize SDL2
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::cerr << "SDL_Init Error: " << SDL_GetError() << std::endl;
        return -1;
    }
    SDL_Window* window = SDL_CreateWindow("CUDA Ray Tracer", SDL_WINDOWPOS_CENTERED,
                                          SDL_WINDOWPOS_CENTERED, WIDTH, HEIGHT, 0);
    SDL_Renderer* renderer = SDL_CreateRenderer(window, -1, 0);
    SDL_Texture* texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888,
                                             SDL_TEXTUREACCESS_STATIC, WIDTH, HEIGHT);

    // Allocate device framebuffer
    uchar4* dev_framebuffer = nullptr;
    size_t fb_size = WIDTH * HEIGHT * sizeof(uchar4);
    cudaMalloc(&dev_framebuffer, fb_size);

    // Load a test OBJ scene
    std::vector<Vec3> vertices;
    std::vector<int> indices;
    const char* scene_file = (argc > 1) ? argv[1] : "scene.obj";
    loadOBJ(scene_file, vertices, indices);
    std::cout << "Loaded " << (vertices.size()) << " vertices (" 
              << (indices.size()/3) << " triangles)" << std::endl;

    // Launch clear kernel
    dim3 block(16, 16);
    dim3 grid((WIDTH + block.x - 1) / block.x, (HEIGHT + block.y - 1) / block.y);
    clear_kernel<<<grid, block>>>(dev_framebuffer);
    cudaDeviceSynchronize();

    // Copy back and display once
    std::vector<uchar4> host_fb(WIDTH * HEIGHT);
    cudaMemcpy(host_fb.data(), dev_framebuffer, fb_size, cudaMemcpyDeviceToHost);

    SDL_UpdateTexture(texture, nullptr, host_fb.data(), WIDTH * sizeof(uchar4));
    SDL_RenderClear(renderer);
    SDL_RenderCopy(renderer, texture, nullptr, nullptr);
    SDL_RenderPresent(renderer);

    // Simple event loop
    bool quit = false;
    SDL_Event e;
    while (!quit) {
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT) quit = true;
        }
    }

    // Cleanup
    cudaFree(dev_framebuffer);
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
