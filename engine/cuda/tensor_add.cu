
#include "../memory/gpu_tensor.cuh"

#include <iostream>
#include <vector>
#include <stdexcept>
#include <limits>
#include <cmath>

using namespace std;


// GPU-side mathematical computation
__global__ void tensorAddKernel(const float* A,const float* B,float* C, size_t N)
{

    size_t idx =static_cast<size_t>(blockIdx.x)* blockDim.x+ threadIdx.x;

    if (idx < N)
    {

        C[idx] = A[idx] + B[idx];
    }
}


// CPU-side tensor operation
void tensor_add(const GPUTensor& A,const GPUTensor& B,GPUTensor& C)
 {
    // Validate tensor dimensions
    if (A.get_shape() != B.get_shape() || A.get_shape() != C.get_shape()) 
    {

        throw invalid_argument("Tensor shapes must match for addition");
    }
    size_t N = A.get_numel();

    int threads = 256;

    size_t blocks = N / threads + (N % threads != 0);


    if (blocks > numeric_limits<int>::max()) 
    {
        throw overflow_error("Grid size is too large");
    }
    // Launch the CUDA kernel
    tensorAddKernel<<<static_cast<int>(blocks), threads>>>(A.get_device_data(),B.get_device_data(),C.get_device_data(),N);


    // Check kernel launch errors
    checkCuda(cudaGetLastError());


    // Wait for GPU computation to finish
    checkCuda(cudaDeviceSynchronize());
}


int main() {

    try 
    {
        GPUTensor A({2, 3});
        GPUTensor B({2, 3});
        GPUTensor C({2, 3});


        // Create CPU input data
        vector<float> host_A =
        {

            1.0f, 2.0f, 3.0f,
            4.0f, 5.0f, 6.0f
        };

        vector<float> host_B = 
        {

            7.0f, 8.0f, 9.0f,
            10.0f, 11.0f, 12.0f
        };


        // Transfer input values to GPU
        A.copy_from_host(host_A);

        B.copy_from_host(host_B);


        // Execute tensor addition on GPU
        tensor_add(A, B, C);


        // Retrieve the result
        vector<float> output = C.copy_to_host();


        cout << "Tensor A: ";

        for (float value : host_A) 
        {
            cout << value << " ";
        }

        cout << "\nTensor B: ";

        for (float value : host_B)
        {
            cout << value << " ";
        }

        cout << "\nTensor C: ";

        for (float value : output) 
        {
            cout << value << " ";
        }

        cout << endl;

        // Verify correctness
        vector<float> expected = 
        {
            8.0f, 10.0f, 12.0f,
            14.0f, 16.0f, 18.0f
        };

        bool correct = true;

        for (size_t i = 0; i < output.size(); i++) 
        {
            if (!isfinite(output[i]) ||fabs(output[i] - expected[i]) > 1e-5f)
            {
                correct = false;
                break;
            }
        }

        if (correct)
        {
            cout << "\nTEST PASSED: "
                 << "CUDA tensor addition is correct\n";
        } 
        else 
        {
            cout << "\nTEST FAILED\n";
            return 1;
        }

    } catch (const exception& error) 
    {
        cerr << error.what() << endl;
        return 1;
    }

    return 0;
}
