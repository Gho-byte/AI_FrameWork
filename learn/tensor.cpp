#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>

using std::aligned_alloc;
using std::cout;
using std::endl;
using std::chrono::high_resolution_clock;

struct Tensor {
  int rows, cols;
  float *values;
  size_t poll_size;

  Tensor(int _rows, int _cols, float init_value = 0.0f)
      : rows(_rows), cols(_cols) {
    poll_size = static_cast<size_t>(rows) * cols * sizeof(float) + 31;
    poll_size = poll_size & ~31ULL;
    values = static_cast<float *>(aligned_alloc(32, poll_size));
    FillTensor(init_value);
  }

  ~Tensor() {
    if (values != nullptr)
      free(values);
  }

  Tensor(const Tensor &) = delete;
  Tensor &operator=(const Tensor &) = delete;

  Tensor(Tensor &&other)noexcept: rows(other.rows), cols(other.cols), poll_size(other.poll_size), values(other.values)
  {
    other.values = nullptr;
  }

  Tensor &operator=(Tensor &&other)noexcept
  {
    if (&other != this)
    {
      if (values != nullptr)
        free(values);

      rows = other.rows;
      cols = other.cols;
      poll_size = other.poll_size;
      values = other.values;

      other.values = nullptr;
    }
    return *this;
  }

  void FillTensor(float fill = 0.0f) {
    size_t real_size = static_cast<size_t>(rows) * cols;
    size_t pollSize = poll_size / sizeof(float);

    for (size_t i = 0; i < real_size; i++)
      *(values + i) = fill;

    for (size_t i = real_size; i < pollSize; i++)
      *(values + i) = 0.0f;
  }

  void print() {
    for (int row = 0; row < rows; row++) {
      for (int col = 0; col < cols; col++) {
        cout << *(values + cols * row + col) << " ";
      }
      cout << endl;
    }
  }

  int transpose(Tensor *dst) {
    if (rows != dst->cols || cols != dst->rows)
      return -1;

    const int CHUNK_SIZE = 16;
    for (int x_chunk = 0; x_chunk < cols; x_chunk += CHUNK_SIZE) {

      size_t x_edge = std::min(x_chunk + CHUNK_SIZE, cols);

      for (int y_chunk = 0; y_chunk < rows; y_chunk += CHUNK_SIZE) {

        size_t y_edge = std::min(y_chunk + CHUNK_SIZE, rows);

        for (size_t x = x_chunk; x < x_edge; x++) {
          for (size_t y = y_chunk; y < y_edge; y++) {
            *(dst->values + rows * x + y) = *(values + cols * y + x);
          }
        }
      }
    }

    return 0;
  }

  Tensor operator*(Tensor *other) {
    if (rows != other->cols || cols != other->rows)
      return Tensor(rows, other->cols);

    Tensor output = Tensor(rows, other->cols);

    for (int i = 0; i < rows; i++) {
      for (int k = 0; k < cols; k++) {
        for (int j = 0; j < other->cols; j++)
          *(output.values + i * other->cols + j) += *(values + i * cols + k) * *(other->values + k * other->cols + j);
      }
    }

    return output;
  }
};

void fast_mul(Tensor *A, Tensor *B, Tensor *C) {
  for (int i = 0; i < A->rows; i++) {
    for (int k = 0; k < A->cols; k++) {
      for (int j = 0; j < B->cols; j++)
        *(C->values + i * B->cols + j) +=
            *(A->values + i * A->cols + k) * *(B->values + k * B->cols + j);
    }
  }
}

void long_mul(Tensor *A, Tensor *B, Tensor *C) {
  for (int i = 0; i < A->rows; i++) {
    for (int j = 0; j < B->cols; j++) {
      for (int k = 0; k < A->cols; k++)
        *(C->values + i * B->cols + j) +=
            *(A->values + i * A->cols + k) * *(B->values + k * B->cols + j);
    }
  }
}

int main() {
  // Tensor A = Tensor(2, 10, 10);
  // Tensor B = Tensor(10, 2);

  // A.print();
  // B.print();

  // A.transpose(&B);

  // cout << "=== After Transpose ===" << endl;
  // A.print();
  // B.print();
  // // A.print();
  // // B.print();
   Tensor A = Tensor(1024, 1024, 4.6f);
   Tensor B = Tensor(1024, 1024, 8.9f);
   Tensor C = Tensor(1024, 1024, 0.0f);

  auto fast_start = high_resolution_clock::now();
  fast_mul(&A, &B, &C);
  auto fast_end = high_resolution_clock::now();
  auto fast_duration =
  std::chrono::duration_cast<std::chrono::milliseconds>(fast_end -
  fast_start);

  // cout << "First Value in C: " << C.values[0] << endl;

  C.FillTensor(0.0f);

  auto long_start = high_resolution_clock::now();
  long_mul(&A, &B, &C);
  auto long_end = high_resolution_clock::now();
  auto long_duration =
  std::chrono::duration_cast<std::chrono::milliseconds>(long_end -
  long_start);

  cout << "Fast Function Duration : " << fast_duration.count() << "ms" <<
  endl; cout << "Long Function Duration : " << long_duration.count() << "ms"
  << endl;

  // cout << "First Value in C: " << C.values[0] << endl;

  return 0;
}
