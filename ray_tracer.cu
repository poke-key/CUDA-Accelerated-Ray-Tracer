#include <iostream>

using namespace std;

int main() {
    // this takes no arguments
    cudaError_t err = cudaDeviceSynchronize();
    cout << "Hello World!"
              << cudaGetErrorString(err) << endl; 
    return 0;
}
