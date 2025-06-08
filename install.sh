# SDL
git submodule update --recursive --remote

cd SDL
./autogen.sh
./configure --prefix=$(pwd)/local
make -j$(nproc)
make install

cd ..

export PATH=/opt/nvidia/hpc_sdk/…/bin/:$PATH
export DISPLAY=localhost:10.0
