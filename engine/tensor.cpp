
#include <iostream>
#include <vector>
#include <cstddef>
#include <stdexcept>

using namespace std;

class Tensor {

private:

    vector<size_t> shape;
    vector<size_t> strides;
    vector<float> data;

    size_t numel;

public:

    Tensor(const vector<size_t>& dimensions) 
    {
        shape = dimensions;

        numel = 1;

        for (size_t dim : shape) 
        {
            if (dim == 0)
            {
                throw invalid_argument(
                    "Tensor dimensions must be positive"
                );
            }
            numel *= dim;
        }

        strides.resize(shape.size());

        size_t stride = 1;

        for (size_t i = shape.size(); i > 0; --i) {

            strides[i - 1] = stride;

            stride *= shape[i - 1];
        }

        data.resize(numel, 0.0f);
    }

    size_t get_numel() const
    {
        return numel;
    }

    size_t get_memory_size() const
    {
        return numel * sizeof(float);
    }

    size_t get_offset(const vector<size_t>& indices) const
     {
        if (indices.size() != shape.size()) 
        {
            throw invalid_argument("Incorrect number of indices");
        }

        size_t offset = 0;

        for (size_t i = 0; i < indices.size(); i++)
        {
            if (indices[i] >= shape[i]) 
            {
                throw out_of_range("Tensor index out of bounds");
            }
            offset += indices[i] * strides[i];
        }

        return offset;
    }

    void set(
        const vector<size_t>& indices,
        float value
    ) {

        size_t offset = get_offset(indices);

        data[offset] = value;
    }

    float get(
        const vector<size_t>& indices
    ) const {

        size_t offset = get_offset(indices);

        return data[offset];
    }

    void print_info() const 
    {
        cout << "Shape: ";

        for (size_t dim : shape) {
            cout << dim << " ";
        }

        cout << "\nStrides: ";

        for (size_t stride : strides) {
            cout << stride << " ";
        }

        cout << "\nTotal elements: "
             << numel;

        cout << "\nMemory size: "
             << get_memory_size()
             << " bytes";

        cout << "\nData type: FP32";

        cout << "\nDevice: CPU";

        cout << "\nFlattened data: ";

        for (float value : data) {
            cout << value << " ";
        }

        cout << endl;
    }
};


int main() {

    Tensor tensor({2, 3});

    tensor.set({0, 0}, 1.0f);
    tensor.set({0, 1}, 2.0f);
    tensor.set({0, 2}, 3.0f);

    tensor.set({1, 0}, 4.0f);
    tensor.set({1, 1}, 5.0f);
    tensor.set({1, 2}, 6.0f);

    tensor.print_info();

    cout << "\nElement at (1, 2): "
         << tensor.get({1, 2})
         << endl;

    return 0;
}
