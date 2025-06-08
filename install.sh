# SDL
git submodule update --recursive --remote

cd SDL
./autogen.sh
./configure --prefix=$(pwd)/local
make -j$(nproc)
make install

cd ..

export PATH=/opt/nvidia/hpc_sdk/…/bin/:$PATH

# uncomment/change this as necessary; read README for more information
# export DISPLAY=localhost:11


