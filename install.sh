# SDL
git submodule update --recursive --remote

cd SDL
./autogen.sh
./configure --prefix=$(pwd)/local
make -j$(nproc)
make install

cd ..

export PATH=/opt/nvidia/hpc_sdk/…/bin/:$PATH

# run "xauth list" in your terminal, find YOUR SPECIFIC PORT
#
# bender.engr.ucr.edu/unix:12  MIT-MAGIC-COOKIE-1  ...
#
# there are likely multiple of these, you need to guess and check


# MAKE SURE :<num> in export line matches :<num> after bender.engr.ucr.edu
# UNCOMMENT BEFORE RUNNING

export DISPLAY=localhost:12

# test with "xeyes"

# if there are so many, you can reset them by doing 
# 
# rm -f ~/.Xauthority
#
# then restarting the server and attempting this again
