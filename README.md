# Concurrent Programming Algorithms

A collection of parallel and concurrent implementations of classical algorithms from the Concurrent Programming course at Jagiellonian University. This repository demonstrates various approaches to concurrent computing including GPU acceleration (CUDA), shared-memory parallelization (OpenMP), and multi-threading with C++ standard library.

## Project Overview

This project implements classic algorithms using three different concurrent programming paradigms to explore performance characteristics, scalability, and practical applications of concurrent computing.

## Implemented Algorithms

### GPU-Accelerated (CUDA)
CUDA implementations leverage NVIDIA GPUs for massive parallelization:

- **3SUM** (`3sum.cu`) - Find all unique triplets in an array that sum to a target value
- **Matrix Multiplication** (`matrix_multiplication.cu`) - Compute the product of two matrices using GPU threads
- **Prefix Sum** (`prefix_sum.cu`) - Parallel scan algorithm for cumulative sum computation
- **Sorting** (`sort.cu`) - Parallel sorting implementation optimized for GPU execution
- **LCS (Longest Common Subsequence)** (`lcs.cu`) - Find the longest sequence common to two strings
- **Connected Components** (`connected_components.cu`) - Identify connected components in an undirected graph
- **Divisor** (`divisor.cu`) - Find divisors of numbers using parallel computation

### Shared-Memory Parallelization (OpenMP)
OpenMP implementations use directives for multi-core CPU parallelization:

- **Floyd-Warshall Algorithm** (`floyd_warshall_omp.cpp`) - All-pairs shortest path computation with OpenMP
- **Matrix Multiplication** (`matrix_multiplication_omp.cpp`) - Compute matrix product using parallel loops

### Multi-Threading (C++ std::thread)
C++ standard library threading implementations for fine-grained concurrent control:

- **Floyd-Warshall Algorithm** (`floyd_warshall_std_thread.cpp`) - All-pairs shortest path using explicit threads
- **Matrix Multiplication** (`matrix_multiplication_std_thread.cpp`) - Matrix multiplication with thread pool pattern

## Project Structure

```
├── README.md                              # This file
├── 3sum.cu                                # 3SUM (CUDA)
├── blockchain.cu                          # Blockchain (CUDA)
├── connected_components.cu                # Connected Components (CUDA)
├── divisor.cu                             # Divisor Calculation (CUDA)
├── floyd_warshall_omp.cpp                 # Floyd-Warshall (OpenMP)
├── floyd_warshall_std_thread.cpp          # Floyd-Warshall (std::thread)
├── lcs.cu                                 # LCS (CUDA)
├── matrix_multiplication.cu               # Matrix Multiplication (CUDA)
├── matrix_multiplication_omp.cpp          # Matrix Multiplication (OpenMP)
├── matrix_multiplication_std_thread.cpp   # Matrix Multiplication (std::thread)
├── prefix_sum.cu                          # Prefix Sum (CUDA)
└── sort.cu                                # Sorting (CUDA)
```

## Key Learning Outcomes

This project demonstrates:

- **Parallelism Paradigms**: Comparison of GPU computing, loop-level parallelism, and explicit threading
- **Performance Optimization**: Techniques for optimizing concurrent code across different hardware
- **Scalability Analysis**: Understanding algorithm behavior under different thread/core configurations
- **Synchronization Patterns**: Managing concurrent access to shared resources
- **Algorithm Adaptation**: Restructuring classical algorithms for concurrent execution

## Course Context

Implemented as part of the **Concurrent Programming** course at Jagiellonian University.