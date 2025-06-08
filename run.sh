# compile + run (for now)

nvc++ -mp=gpu -target=gpu     -I./include     $(./SDL/local/bin/sdl2-config --cflags)     src/ray_tracer.cu     -o ray_tracer     $(./SDL/local/bin/sdl2-config --libs)

./ray_tracer