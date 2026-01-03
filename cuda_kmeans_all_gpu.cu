/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*   File:         cuda_kmeans_all_gpu.cu                                     */
/*   Description:  CUDA implementation of K-means clustering algorithm        */
/*                 Full GPU offload - all operations on GPU                   */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include "kmeans.h"
#include "alloc.h"
#include "error.h"

#ifdef __CUDACC__
inline void checkCuda(cudaError_t e) {
    if (e != cudaSuccess) {
        error("CUDA Error %d: %s\n", e, cudaGetErrorString(e));
    }
}

inline void checkLastCudaError() {
    checkCuda(cudaGetLastError());
}
#endif

__device__ int get_tid(){
    return threadIdx.x + blockDim.x * blockIdx.x;
}

__host__ __device__ inline static
float euclid_dist_2_transpose(int    numCoords,
                              int    numObjs,
                              int    numClusters,
                              float *objects,
                              float *clusters,
                              int    objectId,
                              int    clusterId)
{
    int i;
    float ans = 0.0;
    float temp;

    for(i = 0; i < numCoords; i++) {
        temp = objects[numObjs * i + objectId] - clusters[numClusters * i + clusterId];
        ans += temp * temp;
    }
    return ans;
}

/* Find nearest cluster AND accumulate partial sums for centroid update */
__global__ static
void find_nearest_cluster(int numCoords,
                          int numObjs,
                          int numClusters,
                          float *deviceobjects,           //  [numCoords][numObjs]
                          int *devicenewClusterSize,      //  [numClusters]
                          float *devicenewClusters,       //  [numCoords][numClusters]
                          float *deviceClusters,          //  [numCoords][numClusters]
                          int *deviceMembership,          //  [numObjs]
                          float *devdelta)
{
    /* Shared memory layout:
     * - deltas[blockDim.x]
     * - shmem_clusters[numCoords * numClusters]
     * - shmem_newClusters_tmp[numCoords * numClusters]
     * - shmem_newClusterSize_tmp[numClusters]
     */
    extern __shared__ char shmem[];
    
    int *deltas = (int *)shmem;
    float *shmem_clusters = (float *)(shmem + blockDim.x * sizeof(int));
    float *shmem_newClusters_tmp = (float *)(shmem + blockDim.x * sizeof(int) + 
                                              numClusters * numCoords * sizeof(float));
    int *shmem_newClusterSize_tmp = (int *)(shmem + blockDim.x * sizeof(int) + 
                                             2 * numClusters * numCoords * sizeof(float));

    int tid = get_tid();
    int local_tid = threadIdx.x;
    int n, m;

    /* Cooperatively load clusters and initialize accumulation arrays */
    for(n = local_tid; n < numClusters; n += blockDim.x) {
        for(m = 0; m < numCoords; m++) {
            shmem_clusters[numClusters * m + n] = deviceClusters[numClusters * m + n];
            shmem_newClusters_tmp[numClusters * m + n] = 0;
        }
        shmem_newClusterSize_tmp[n] = 0;
    }
    __syncthreads();

    if (tid < numObjs) {
        int   index, i;
        float dist, min_dist;

        /* Find nearest cluster */
        index = 0;
        min_dist = euclid_dist_2_transpose(numCoords, numObjs, numClusters, 
                                           deviceobjects, shmem_clusters, tid, 0);

        for (i = 1; i < numClusters; i++) {
            dist = euclid_dist_2_transpose(numCoords, numObjs, numClusters, 
                                           deviceobjects, shmem_clusters, tid, i);

            if (dist < min_dist) {
                min_dist = dist;
                index    = i;
            }
        }

        deltas[local_tid] = 0;
        if (deviceMembership[tid] != index) {
            deltas[local_tid] = 1;
        }

        deviceMembership[tid] = index;

        /* Accumulate partial sums in shared memory using atomics */
        atomicAdd(&(shmem_newClusterSize_tmp[index]), 1);
        for(i = 0; i < numCoords; i++) {
            atomicAdd(&(shmem_newClusters_tmp[i * numClusters + index]), 
                     deviceobjects[i * numObjs + tid]);
        }

        __syncthreads();

        /* Block-level reduction for delta */
        for (int j = blockDim.x / 2; j > 0; j >>= 1) {
            if (local_tid < j) {
                deltas[local_tid] += deltas[local_tid + j];
            }
            __syncthreads();
        }
        
        if (local_tid == 0) {
            atomicAdd(devdelta, (float)deltas[0]);
        }
    }

    /* Write block's partial sums to global memory */
    for(n = local_tid; n < numClusters * numCoords; n += blockDim.x) {
        atomicAdd(&(devicenewClusters[n]), shmem_newClusters_tmp[n]);
        if(n < numClusters) {
            atomicAdd(&(devicenewClusterSize[n]), shmem_newClusterSize_tmp[n]);
        }
    }
}

/* Update cluster centroids on GPU */
__global__ static
void update_centroids(int numCoords,
                      int numClusters,
                      int *devicenewClusterSize,     //  [numClusters]
                      float *devicenewClusters,      //  [numCoords][numClusters]
                      float *deviceClusters)         //  [numCoords][numClusters]
{
    int tid = get_tid();
    int cluster = tid % numClusters;
    int clusterSize;

    if(tid < numClusters * numCoords) {
        clusterSize = devicenewClusterSize[cluster];
        if(clusterSize > 0) {
            deviceClusters[tid] = devicenewClusters[tid] / clusterSize;
        }
    }
}

void kmeans_gpu(float *objects,
                int     numCoords,
                int     numObjs,
                int     numClusters,
                float   threshold,
                long    loop_threshold,
                int    *membership,
                float  *clusters,
                int     blockSize)
{
    double timing = wtime(), timing_internal, tmp_timer;
    double timer_min = 1e42, timer_max = 0;
    double G_timer = 0;
    
    int    loop = 0;
    int    i, j;
    float  delta = 0, *dev_delta_ptr;
    
    float **dimObjects  = (float**) calloc_2d(numCoords, numObjs, sizeof(float));
    float **dimClusters = (float**) calloc_2d(numCoords, numClusters, sizeof(float));
    
    float *deviceObjects;
    float *deviceClusters, *devicenewClusters;
    int   *deviceMembership;
    int   *devicenewClusterSize;

    printf("\n|-----------Full-offload GPU Kmeans---------|\n\n");

    /* Transpose objects */
    for (i = 0; i < numObjs; i++) {
        for (j = 0; j < numCoords; j++) {
            dimObjects[j][i] = objects[i * numCoords + j];
        }
    }

    /* Initialize transposed clusters */
    for (i = 0; i < numCoords; i++) {
        for (j = 0; j < numClusters; j++) {
            dimClusters[i][j] = dimObjects[i][j];
        }
    }

    for (i = 0; i < numObjs; i++) membership[i] = -1;

    timing = wtime() - timing;
    printf("t_alloc: %lf ms\n\n", 1000*timing);
    timing = wtime();

    const unsigned int numThreadsPerClusterBlock = (numObjs > blockSize) ? blockSize : numObjs;
    const unsigned int numClusterBlocks = (numObjs + numThreadsPerClusterBlock - 1) / numThreadsPerClusterBlock;
    
    /* Shared memory: deltas + clusters + newClusters + newClusterSize */
    const unsigned int clusterBlockSharedDataSize = 
        numThreadsPerClusterBlock * sizeof(int) + 
        2 * numClusters * numCoords * sizeof(float) + 
        numClusters * sizeof(int);

    /* Grid/block for update_centroids kernel */
    const unsigned int centroidThreads = (numClusters * numCoords > blockSize) ? blockSize : numClusters * numCoords;
    const unsigned int centroidBlocks = (numClusters * numCoords + centroidThreads - 1) / centroidThreads;

    checkCuda(cudaMalloc(&deviceObjects, numObjs * numCoords * sizeof(float)));
    checkCuda(cudaMalloc(&deviceClusters, numClusters * numCoords * sizeof(float)));
    checkCuda(cudaMalloc(&devicenewClusters, numClusters * numCoords * sizeof(float)));
    checkCuda(cudaMalloc(&deviceMembership, numObjs * sizeof(int)));
    checkCuda(cudaMalloc(&devicenewClusterSize, numClusters * sizeof(int)));
    checkCuda(cudaMalloc(&dev_delta_ptr, sizeof(float)));
    
    timing = wtime() - timing;
    printf("t_alloc_gpu: %lf ms\n\n", 1000*timing);
    timing = wtime();

    checkCuda(cudaMemcpy(deviceObjects, dimObjects[0],
              numObjs * numCoords * sizeof(float), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(deviceClusters, dimClusters[0],
              numClusters * numCoords * sizeof(float), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(deviceMembership, membership,
              numObjs * sizeof(int), cudaMemcpyHostToDevice));
    
    timing = wtime() - timing;
    printf("t_get_gpu: %lf ms\n\n", 1000*timing);
    timing = wtime();

    do {
        timing_internal = wtime();
        tmp_timer = wtime();

        /* Reset accumulators and delta */
        checkCuda(cudaMemset(devicenewClusters, 0, numClusters * numCoords * sizeof(float)));
        checkCuda(cudaMemset(devicenewClusterSize, 0, numClusters * sizeof(int)));
        checkCuda(cudaMemset(dev_delta_ptr, 0, sizeof(float)));
        
        /* Find nearest clusters and accumulate partial sums */
        find_nearest_cluster<<<numClusterBlocks, numThreadsPerClusterBlock, clusterBlockSharedDataSize>>>
            (numCoords, numObjs, numClusters,
             deviceObjects, devicenewClusterSize, devicenewClusters,
             deviceClusters, deviceMembership, dev_delta_ptr);

        cudaDeviceSynchronize(); 
        checkLastCudaError();

        /* Update cluster centroids on GPU */
        update_centroids<<<centroidBlocks, centroidThreads>>>
            (numCoords, numClusters, devicenewClusterSize, devicenewClusters, deviceClusters);

        cudaDeviceSynchronize(); 
        checkLastCudaError();
        
        tmp_timer = wtime() - tmp_timer;
        G_timer += tmp_timer;

        /* Only copy delta to check convergence */
        checkCuda(cudaMemcpy(&delta, dev_delta_ptr, sizeof(float), cudaMemcpyDeviceToHost));

        delta /= numObjs;
        loop++;

        timing_internal = wtime() - timing_internal;
        if (timing_internal < timer_min) timer_min = timing_internal;
        if (timing_internal > timer_max) timer_max = timing_internal;
        
    } while (delta > threshold && loop < loop_threshold);

    /* Copy final results back */
    checkCuda(cudaMemcpy(dimClusters[0], deviceClusters, 
              numClusters * numCoords * sizeof(float), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(membership, deviceMembership, 
              numObjs * sizeof(int), cudaMemcpyDeviceToHost));

    /* Convert back to original layout */
    for (i = 0; i < numClusters; i++) {
        for (j = 0; j < numCoords; j++) {
            clusters[i * numCoords + j] = dimClusters[j][i];
        }
    }

    timing = wtime() - timing;
    printf("nloops = %d  : total = %lf ms\n\t-> t_loop_avg = %lf ms\n\t-> t_loop_min = %lf ms\n\t-> t_loop_max = %lf ms\n\n|-------------------------------------------|\n",
           loop, 1000*timing, 1000*timing/loop, 1000*timer_min, 1000*timer_max);
    printf("t_GPU = %lf ms\n", 1000*G_timer);

    char outfile_name[1024] = {0};
    sprintf(outfile_name, "Execution_logs/Sz-%ld_Coo-%d_Cl-%d.csv", 
            numObjs*numCoords*sizeof(float)/(1024*1024), numCoords, numClusters);
    FILE* fp = fopen(outfile_name, "a+");
    if(fp) {
        fprintf(fp, "%s,%d,%lf,%lf,%lf\n", "AllGPU", blockSize, timing/loop, timer_min, timer_max);
        fclose(fp);
    }

    checkCuda(cudaFree(deviceObjects));
    checkCuda(cudaFree(deviceClusters));
    checkCuda(cudaFree(devicenewClusters));
    checkCuda(cudaFree(deviceMembership));
    checkCuda(cudaFree(devicenewClusterSize));
    checkCuda(cudaFree(dev_delta_ptr));

    free(dimObjects[0]);
    free(dimObjects);
    free(dimClusters[0]);
    free(dimClusters);

    return;
}
