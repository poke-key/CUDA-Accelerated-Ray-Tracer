// CPU RENDERER

#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

#include <SDL.h>

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

struct vec3
{
    float x, y, z;
    vec3() : x(0), y(0), z(0) {}
    vec3(float xx, float yy, float zz) : x(xx), y(yy), z(zz) {}

    vec3 operator+(const vec3 &other) const { return vec3(x + other.x, y + other.y, z + other.z); }
    vec3 operator-(const vec3 &other) const { return vec3(x - other.x, y - other.y, z - other.z); }
    vec3 operator*(float t) const { return vec3(x * t, y * t, z * t); }
    float length() const { return sqrt(x * x + y * y + z * z); }
    vec3 normalize() const
    {
        float l = length();
        return l > 0 ? *this * (1.0f / l) : vec3();
    }
};

struct Triangle
{
    vec3 v0, v1, v2;
    Triangle(const vec3 &a, const vec3 &b, const vec3 &c) : v0(a), v1(b), v2(c) {}
};

struct Camera
{
    vec3 position;
    vec3 target;
    vec3 up;
    float fov;
    float aspect;
    float near_plane;
    float far_plane;

    Camera(int width, int height)
        : position(0, 0, 5), target(0, 0, 0), up(0, 1, 0),
          fov(45.0f), aspect(float(width) / height), near_plane(0.1f), far_plane(100.0f) {}
};

uint32_t vec3_to_pixel(const vec3 &c)
{
    int r = static_cast<int>(255.999 * std::max(0.0f, std::min(1.0f, c.x)));
    int g = static_cast<int>(255.999 * std::max(0.0f, std::min(1.0f, c.y)));
    int b = static_cast<int>(255.999 * std::max(0.0f, std::min(1.0f, c.z)));
    return (255 << 24) | (r << 16) | (g << 8) | b;
}

std::vector<Triangle> triangles;
vec3 model_center;
float model_scale = 1.0f;
Camera camera(800, 600);

// Rotation angles
float rotation_x = 0.0f;
float rotation_y = 0.0f;

// Matrix operations
vec3 matrix_multiply(const float matrix[16], const vec3 &v)
{
    float x = matrix[0] * v.x + matrix[4] * v.y + matrix[8] * v.z + matrix[12];
    float y = matrix[1] * v.x + matrix[5] * v.y + matrix[9] * v.z + matrix[13];
    float z = matrix[2] * v.x + matrix[6] * v.y + matrix[10] * v.z + matrix[14];
    float w = matrix[3] * v.x + matrix[7] * v.y + matrix[11] * v.z + matrix[15];

    if (w != 0.0f)
    {
        x /= w;
        y /= w;
        z /= w;
    }

    return vec3(x, y, z);
}

void create_rotation_matrix(float rx, float ry, float matrix[16])
{
    float cx = cos(rx), sx = sin(rx);
    float cy = cos(ry), sy = sin(ry);

    // Combined X and Y rotation matrix
    matrix[0] = cy;
    matrix[4] = 0;
    matrix[8] = sy;
    matrix[12] = 0;
    matrix[1] = sx * sy;
    matrix[5] = cx;
    matrix[9] = -sx * cy;
    matrix[13] = 0;
    matrix[2] = -cx * sy;
    matrix[6] = sx;
    matrix[10] = cx * cy;
    matrix[14] = 0;
    matrix[3] = 0;
    matrix[7] = 0;
    matrix[11] = 0;
    matrix[15] = 1;
}

void create_view_matrix(const Camera &cam, float matrix[16])
{
    vec3 forward = (cam.target - cam.position).normalize();
    vec3 right = vec3(forward.y * cam.up.z - forward.z * cam.up.y,
                      forward.z * cam.up.x - forward.x * cam.up.z,
                      forward.x * cam.up.y - forward.y * cam.up.x)
                     .normalize();
    vec3 up = vec3(right.y * forward.z - right.z * forward.y,
                   right.z * forward.x - right.x * forward.z,
                   right.x * forward.y - right.y * forward.x);

    matrix[0] = right.x;
    matrix[4] = right.y;
    matrix[8] = right.z;
    matrix[12] = -(right.x * cam.position.x + right.y * cam.position.y + right.z * cam.position.z);
    matrix[1] = up.x;
    matrix[5] = up.y;
    matrix[9] = up.z;
    matrix[13] = -(up.x * cam.position.x + up.y * cam.position.y + up.z * cam.position.z);
    matrix[2] = -forward.x;
    matrix[6] = -forward.y;
    matrix[10] = -forward.z;
    matrix[14] = forward.x * cam.position.x + forward.y * cam.position.y + forward.z * cam.position.z;
    matrix[3] = 0;
    matrix[7] = 0;
    matrix[11] = 0;
    matrix[15] = 1;
}

void create_projection_matrix(const Camera &cam, float matrix[16])
{
    float f = 1.0f / tan(cam.fov * 0.5f * M_PI / 180.0f);
    float range = cam.far_plane - cam.near_plane;

    matrix[0] = f / cam.aspect;
    matrix[4] = 0;
    matrix[8] = 0;
    matrix[12] = 0;
    matrix[1] = 0;
    matrix[5] = f;
    matrix[9] = 0;
    matrix[13] = 0;
    matrix[2] = 0;
    matrix[6] = 0;
    matrix[10] = -(cam.far_plane + cam.near_plane) / range;
    matrix[14] = -2 * cam.far_plane * cam.near_plane / range;
    matrix[3] = 0;
    matrix[7] = 0;
    matrix[11] = -1;
    matrix[15] = 0;
}

void load_obj(const std::string &filename)
{
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn, err;

    bool success = tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, filename.c_str());
    if (!warn.empty())
        std::cout << "WARN: " << warn << std::endl;
    if (!err.empty())
        std::cerr << "ERR: " << err << std::endl;
    if (!success)
        throw std::runtime_error("Failed to load OBJ file.");

    std::cout << "Loaded OBJ: " << filename << "\n";
    std::cout << "Vertices: " << (attrib.vertices.size() / 3) << "\n";
    std::cout << "Shapes:   " << shapes.size() << "\n";

    // Calculate bounding box to normalize the model
    vec3 min_bounds(FLT_MAX, FLT_MAX, FLT_MAX);
    vec3 max_bounds(-FLT_MAX, -FLT_MAX, -FLT_MAX);

    std::vector<vec3> all_vertices;
    for (size_t i = 0; i < attrib.vertices.size(); i += 3)
    {
        vec3 v(attrib.vertices[i], attrib.vertices[i + 1], attrib.vertices[i + 2]);
        all_vertices.push_back(v);

        min_bounds.x = std::min(min_bounds.x, v.x);
        min_bounds.y = std::min(min_bounds.y, v.y);
        min_bounds.z = std::min(min_bounds.z, v.z);

        max_bounds.x = std::max(max_bounds.x, v.x);
        max_bounds.y = std::max(max_bounds.y, v.y);
        max_bounds.z = std::max(max_bounds.z, v.z);
    }

    model_center = (min_bounds + max_bounds) * 0.5f;
    vec3 size = max_bounds - min_bounds;
    model_scale = 3.0f / std::max({size.x, size.y, size.z}); // Scale to reasonable size

    std::cout << "Model bounds: (" << min_bounds.x << "," << min_bounds.y << "," << min_bounds.z << ") to ("
              << max_bounds.x << "," << max_bounds.y << "," << max_bounds.z << ")\n";
    std::cout << "Model center: (" << model_center.x << "," << model_center.y << "," << model_center.z << ")\n";
    std::cout << "Model scale: " << model_scale << "\n";

    // Extract triangles
    for (const auto &shape : shapes)
    {
        for (size_t f = 0; f < shape.mesh.indices.size(); f += 3)
        {
            vec3 vertices[3];
            bool valid_triangle = true;

            for (int i = 0; i < 3; i++)
            {
                int vi = shape.mesh.indices[f + i].vertex_index;
                if (vi < 0 || vi >= (int)all_vertices.size())
                {
                    valid_triangle = false;
                    break;
                }

                vertices[i] = all_vertices[vi];
                // Normalize vertex
                vertices[i] = (vertices[i] - model_center) * model_scale;
            }

            if (valid_triangle)
            {
                triangles.emplace_back(vertices[0], vertices[1], vertices[2]);
            }
        }
    }

    std::cout << "Extracted " << triangles.size() << " triangles.\n";
}

// Simple line drawing using Bresenham's algorithm
void draw_line(std::vector<uint32_t> &pixels, int width, int height,
               int x0, int y0, int x1, int y1, uint32_t color)
{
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

// Project 3D point to 2D screen coordinates with proper 3D pipeline
bool project_point(const vec3 &world_pos, int width, int height, int &x, int &y)
{
    // Apply rotation
    float rotation_matrix[16];
    create_rotation_matrix(rotation_x, rotation_y, rotation_matrix);
    vec3 rotated = matrix_multiply(rotation_matrix, world_pos);

    // Apply view transformation
    float view_matrix[16];
    create_view_matrix(camera, view_matrix);
    vec3 view_pos = matrix_multiply(view_matrix, rotated);

    // Apply projection
    float proj_matrix[16];
    create_projection_matrix(camera, proj_matrix);
    vec3 clip_pos = matrix_multiply(proj_matrix, view_pos);

    // Check if behind camera
    if (clip_pos.z < -1.0f || clip_pos.z > 1.0f)
        return false;

    // Convert to screen coordinates
    x = static_cast<int>((clip_pos.x + 1.0f) * 0.5f * width);
    y = static_cast<int>((1.0f - clip_pos.y) * 0.5f * height);

    return (x >= -100 && x < width + 100 && y >= -100 && y < height + 100);
}

void draw_wireframe(std::vector<uint32_t> &pixels, int width, int height)
{
    int visible_triangles = 0;

    for (const auto &tri : triangles)
    {
        int x0, y0, x1, y1, x2, y2;

        bool v0_visible = project_point(tri.v0, width, height, x0, y0);
        bool v1_visible = project_point(tri.v1, width, height, x1, y1);
        bool v2_visible = project_point(tri.v2, width, height, x2, y2);

        if (v0_visible || v1_visible || v2_visible)
        {
            // Draw triangle edges
            if (v0_visible && v1_visible)
                draw_line(pixels, width, height, x0, y0, x1, y1, 0xFFFFFFFF);
            if (v1_visible && v2_visible)
                draw_line(pixels, width, height, x1, y1, x2, y2, 0xFFFFFFFF);
            if (v2_visible && v0_visible)
                draw_line(pixels, width, height, x2, y2, x0, y0, 0xFFFFFFFF);

            visible_triangles++;
        }
    }

    std::cout << "Drew " << visible_triangles << " triangles\n";
}

int main(int argc, char *argv[])
{
    std::string filename = "";

    if (argc > 1)
    {
        filename = std::string(argv[1]);
    }
    else
    {
        filename = "scene.obj";
    }
    

    const int image_width = 800;
    const int image_height = 600;

    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        std::cerr << "SDL init failed: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_Window *window = SDL_CreateWindow("Scene Render Window",
                                          SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                          image_width, image_height, SDL_WINDOW_SHOWN);
    if (!window)
    {
        std::cerr << "Window creation failed: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_Renderer *renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
    SDL_Texture *texture = SDL_CreateTexture(renderer,
                                             SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING, image_width, image_height);

    try
    {
        load_obj(filename);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error loading OBJ: " << e.what() << "\n";
        return 1;
    }

    // Initial camera position to view the trees from the side
    camera.position = vec3(0, 0, 8);
    camera.target = vec3(0, 0, 0);
    rotation_x = 0.0f; // Look straight ahead
    rotation_y = 0.0f;

    std::cout << "Controls:\n";
    std::cout << "Arrow Keys: Rotate model\n";
    std::cout << "W/S: Move camera forward/backward\n";
    std::cout << "ESC: Exit\n";

    bool running = true;
    bool need_redraw = true;
    SDL_Event event;

    while (running)
    {
        while (SDL_PollEvent(&event))
        {
            if (event.type == SDL_QUIT)
                running = false;
            else if (event.type == SDL_KEYDOWN)
            {
                switch (event.key.keysym.sym)
                {
                case SDLK_ESCAPE:
                    running = false;
                    break;
                case SDLK_LEFT:
                    rotation_y -= 0.1f;
                    need_redraw = true;
                    break;
                case SDLK_RIGHT:
                    rotation_y += 0.1f;
                    need_redraw = true;
                    break;
                case SDLK_UP:
                    rotation_x -= 0.1f;
                    need_redraw = true;
                    break;
                case SDLK_DOWN:
                    rotation_x += 0.1f;
                    need_redraw = true;
                    break;
                case SDLK_w:
                    camera.position.z -= 0.5f;
                    need_redraw = true;
                    break;
                case SDLK_s:
                    camera.position.z += 0.5f;
                    need_redraw = true;
                    break;
                }
            }
        }

        if (need_redraw)
        {
            std::vector<uint32_t> pixels(image_width * image_height, 0x00000000); // Black background
            draw_wireframe(pixels, image_width, image_height);

            SDL_UpdateTexture(texture, nullptr, pixels.data(), image_width * sizeof(uint32_t));
            SDL_RenderClear(renderer);
            SDL_RenderCopy(renderer, texture, nullptr, nullptr);
            SDL_RenderPresent(renderer);

            need_redraw = false;
        }

        SDL_Delay(10);
    }

    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    std::cerr << "Done.\n";
    return 0;
}