#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

#include <SDL.h>

#include "geometry.cu"
#include "kernels.cu"
#include "utils.cu"
#include "obj_loader.cu"
#include "camera.cu"
#include "renderer.cu"

int main(int argc, char *argv[])
{

    std::string filename = "scene.obj";
    if (argc > 1)
    {
        filename = argv[1];
    }

    // initialize SDL
    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        std::cerr << "SDL could not initialize! SDL_Error: " << SDL_GetError() << std::endl;
        return -1;
    }

    const int SCREEN_WIDTH = 800;
    const int SCREEN_HEIGHT = 600;
    const float ROTATE_STEP = 0.05f;

    // create window
    SDL_Window *window = SDL_CreateWindow("CUDA Ray Tracer - Press R to toggle Ray Tracing",
                                          SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                          SCREEN_WIDTH, SCREEN_HEIGHT, SDL_WINDOW_SHOWN);
    if (window == nullptr)
    {
        std::cerr << "Window could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        SDL_Quit();
        return -1;
    }

    // create renderer
    SDL_Renderer *renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
    if (renderer == nullptr)
    {
        std::cerr << "Renderer could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    // create texture for pixel buffer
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

    // initialize CUDA
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "Using GPU: " << prop.name << std::endl;

    // load obj file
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

    // pixel buffer
    std::vector<uint32_t> pixels(SCREEN_WIDTH * SCREEN_HEIGHT);

    // event loop
    bool quit = false;
    SDL_Event e;

    std::cout << "Controls:\n";
    std::cout << "  Arrow keys: Rotate model\n";
    std::cout << "  W/S: Zoom Out/In\n";
    std::cout << "  R: Toggle ray tracing mode\n";
    std::cout << "  ESC: Exit\n";
    std::cout << "Current mode: " << "Ray-Tracing" << std::endl;

    auto last_time = std::chrono::high_resolution_clock::now();
    int frame_count = 0;

    while (!quit)
    {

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

                rotation_x = std::max(-1.5f, std::min(1.5f, rotation_x));
            }
        }

        // render
        auto render_start = std::chrono::high_resolution_clock::now();

        render_ray_traced(pixels, SCREEN_WIDTH, SCREEN_HEIGHT);

        auto render_end = std::chrono::high_resolution_clock::now();

        // update texture
        void *texture_pixels;
        int pitch;
        if (SDL_LockTexture(texture, nullptr, &texture_pixels, &pitch) == 0)
        {
            std::memcpy(texture_pixels, pixels.data(), pixels.size() * sizeof(uint32_t));
            SDL_UnlockTexture(texture);
        }

        // clear and render
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);
        SDL_RenderCopy(renderer, texture, nullptr, nullptr);
        SDL_RenderPresent(renderer);

        // calculate and display FPS
        frame_count++;
        auto current_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(current_time - last_time);

        if (duration.count() >= 10000) // Every 10 seconds
        {
            auto render_time = std::chrono::duration_cast<std::chrono::microseconds>(render_end - render_start);
            double fps = frame_count * 1000.0 / duration.count();
            std::cout << "FPS: " << fps << " | Render time: " << render_time.count() / 1000.0 << "ms | Mode: "
                      << "Ray-Tracing" << std::endl;

            frame_count = 0;
            last_time = current_time;
        }
    }

    // cleanup
    cleanup_gpu_memory();
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}