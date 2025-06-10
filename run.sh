# compile + run (for now)

echo "Compiling code..."

# nvc++ -mp=gpu -target=gpu     -I./include     $(./SDL/local/bin/sdl2-config --cflags)     src/ray_tracer.cu     -o ray_tracer     $(./SDL/local/bin/sdl2-config --libs)

nvc++ -mp=gpu -target=gpu     -I./include     $(./SDL/local/bin/sdl2-config --cflags)     src/main4.cu     -o ray_tracer     $(./SDL/local/bin/sdl2-config --libs)

echo "Compilation successful! Executing code..."
./ray_tracer scene.obj

rm -f ray_tracer