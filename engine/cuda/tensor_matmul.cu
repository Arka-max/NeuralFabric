
#include "../memory/gpu_tensor.cuh"

#include <iostream>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <limits>

using namespace std;


// GPU-side matrix multiplication kernel
__global__ void matmulKernel(
    const float* A,
    const float* B,
    float* C,
    size_t M,
    size_t K,
    size_t N
) {

    size_t row =
        static_cast<size_t>(blockIdx.y)
        * blockDim.y
        + threadIdx.y;

    size_t col =
        static_cast<size_t>(blockIdx.x)
        * blockDim.x
        + threadIdx.x;


    if (row < M && col < N) {

        float sum = 0.0f;

        for (size_t k = 0; k < K; k++) {

            sum += A[row * K + k]
                 * B[k * N + col];
        }

        C[row * N + col] = sum;
    }
}


// CPU-side matrix multiplication operator
void tensor_matmul(
    const GPUTensor& A,
    const GPUTensor& B,
    GPUTensor& C
) {

    const auto& shapeA = A.get_shape();
    const auto& shapeB = B.get_shape();
    const auto& shapeC = C.get_shape();


    // Ensure all tensors are matrices
    if (shapeA.size() != 2 ||
        shapeB.size() != 2 ||
        shapeC.size() != 2) {

        throw invalid_argument(
            "Matrix multiplication requires 2D tensors"
        );
    }


    size_t M = shapeA[0];
    size_t K = shapeA[1];
    size_t N = shapeB[1];


    // Validate inner dimensions
    if (shapeA[1] != shapeB[0]) {

        throw invalid_argument(
            "Incompatible input matrix dimensions"
        );
    }


    // Validate output dimensions
    if (shapeC[0] != M ||
        shapeC[1] != N) {

        throw invalid_argument(
            "Incorrect output matrix shape"
        );
    }


    // Prevent unsafe in-place multiplication
    if (C.get_device_data() == A.get_device_data() ||
        C.get_device_data() == B.get_device_data()) {

        throw invalid_argument(
            "Output cannot alias an input tensor"
        );
    }


    // Configure CUDA threads
    dim3 threads(16, 16);

    size_t gridX =
        N / threads.x + (N % threads.x != 0);

    size_t gridY =
        M / threads.y + (M % threads.y != 0);


    // Check device grid limits
    int device;
    cudaDeviceProp properties;

    checkCuda(cudaGetDevice(&device));

    checkCuda(
        cudaGetDeviceProperties(
            &properties, device
        )
    );

    if (gridX >
            static_cast<size_t>(properties.maxGridSize[0]) ||
        gridY >
            static_cast<size_t>(properties.maxGridSize[1])) {

        throw overflow_error(
            "CUDA grid dimensions exceed device limits"
        );
    }


    dim3 blocks(
        static_cast<unsigned int>(gridX),
        static_cast<unsigned int>(gridY)
    );


    // Launch the custom CUDA kernel
    matmulKernel<<<blocks, threads>>>(
        A.get_device_data(),
        B.get_device_data(),
        C.get_device_data(),
        M,
        K,
        N
    );


    checkCuda(cudaGetLastError());

    checkCuda(cudaDeviceSynchronize());
}


int main() {

    try {

        // Create GPU tensors
        GPUTensor A({2, 3});

        GPUTensor B({3, 2});

        GPUTensor C({2, 2});


        // CPU input values
        vector<float> host_A = {

            1.0f, 2.0f, 3.0f,

            4.0f, 5.0f, 6.0f
        };

        vector<float> host_B = {

            7.0f, 8.0f,

            9.0f, 10.0f,

            11.0f, 12.0f
        };


        // Transfer values to GPU
        A.copy_from_host(host_A);

        B.copy_from_host(host_B);


        // Perform GPU matrix multiplication
        tensor_matmul(A, B, C);


        // Retrieve result
        vector<float> output =
            C.copy_to_host();


        cout << "Matrix A:\n";

        for (size_t row = 0; row < 2; row++) {

            for (size_t col = 0; col < 3; col++) {

                cout << host_A[row * 3 + col]
                     << " ";
            }

            cout << endl;
        }


        cout << "\nMatrix B:\n";

        for (size_t row = 0; row < 3; row++) {

            for (size_t col = 0; col < 2; col++) {

                cout << host_B[row * 2 + col]
                     << " ";
            }

            cout << endl;
        }


        cout << "\nMatrix C:\n";

        for (size_t row = 0; row < 2; row++) {

            for (size_t col = 0; col < 2; col++) {

                cout << output[row * 2 + col]
                     << " ";
            }

            cout << endl;
        }


        // Verify correctness
        vector<float> expected = {

            58.0f, 64.0f,

            139.0f, 154.0f
        };


        bool correct = true;

        for (size_t i = 0; i < output.size(); i++) {

            if (!isfinite(output[i]) ||
                fabs(output[i] - expected[i]) > 1e-5f) {

                correct = false;

                break;
            }
        }


        if (correct) {

            cout << "\nTEST PASSED: "
                 << "CUDA matrix multiplication is correct\n";

        } else {

            cout << "\nTEST FAILED\n";

            return 1;
        }

    } catch (const exception& error) {

        cerr << error.what() << endl;

        return 1;
    }

    return 0;
}
