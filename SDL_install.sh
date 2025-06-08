git submodule update --init --recursive --remote

cd SDL
./autogen.sh
./configure --prefix=$(pwd)/local
make -j$(nproc)
make install

cd .. 