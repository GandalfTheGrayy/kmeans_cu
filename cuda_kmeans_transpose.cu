/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*   File:         cuda_kmeans_transpose.cu                                   */
/*   Description:  CUDA implementation of K-means clustering algorithm        */
/*                 Transpose version with column-based memory layout for      */
/*                 coalesced memory access                                    */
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

/* Calculate 1D global thread ID */
__device__ int get_tid(){
    return threadIdx.x + blockDim.x * blockIdx.x;
}

/* Square of Euclidean distance using column-based (transpose) layout */
/* This layout enables coalesced memory access for adjacent threads */
__host__ __device__ inline static
float euclid_dist_2_transpose(int    numCoords,
                              int    numObjs,
                              int    numClusters,
                              float *objects,     // [numCoords][numObjs]
                              float *clusters,    // [numCoords][numClusters]
                              int    objectId,
                              int    clusterId)
{
    int i;
    float ans = 0.0;
    float temp;

    /* Column-based indexing: objects[coord][obj] = objects[numObjs*coord + obj] */
    for(i = 0; i < numCoords; i++) {
        temp = objects[numObjs * i + objectId] - clusters[numClusters * i + clusterId];
        ans += temp * temp;
    }
    return ans;
}

/* Find nearest cluster kernel with transpose layout */
__global__ static
void find_nearest_cluster(int numCoords,
                          int numObjs,
                          int numClusters,
                          float *objects,           //  [numCoords][numObjs]
                          float *deviceClusters,    //  [numCoords][numClusters]
                          int *deviceMembership,    //  [numObjs]
                          float *devdelta)
{
    extern __shared__ int deltas[];

    int tid = get_tid();

    if (tid < numObjs) {
        int   index, i;
        float dist, min_dist;
        int local_tid = threadIdx.x;

        /* Find the cluster id that has minimum distance to object */
        index = 0;
        min_dist = euclid_dist_2_transpose(numCoords, numObjs, numClusters, 
                                           objects, deviceClusters, tid, 0);

        for (i = 1; i < numClusters; i++) {
            dist = euclid_dist_2_transpose(numCoords, numObjs, numClusters, 
                                           objects, deviceClusters, tid, i);

            if (dist < min_dist) {
                min_dist = dist;
                index    = i;
            }
        }

        /* Check if membership changed */
        deltas[local_tid] = 0;
        if (deviceMembership[tid] != index) {
            deltas[local_tid] = 1;
        }

        deviceMembership[tid] = index;

        /* Block-level reduction for delta */
        __syncthreads();
        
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
}

/*
 *  ----------------------------------------
 *  DATA LAYOUT (Transpose version)
 *
 *  objects         [numObjs][numCoords]     <- Input
 *  clusters        [numClusters][numCoords] <- Input/Output
 *  dimObjects      [numCoords][numObjs]     <- Transposed
 *  dimClusters     [numCoords][numClusters] <- Transposed
 *  newClusters     [numCoords][numClusters]
 *  deviceObjects   [numCoords][numObjs]
 *  deviceClusters  [numCoords][numClusters]
 *  ----------------------------------------
 */

void kmeans_gpu(float *objects,      /* in: [numObjs][numCoords] */
                int     numCoords,    /* no. features */
                int     numObjs,      /* no. objects */
                int     numClusters,  /* no. clusters */
                float   threshold,    /* % objects change membership */
                long    loop_threshold,
                int    *membership,   /* out: [numObjs] */
                float  *clusters,     /* out: [numClusters][numCoords] */
                int     blockSize)
{
    double timing = wtime(), timing_internal, tmp_timer;
    double timer_min = 1e42, timer_max = 0;
    double C_timer = 0, G_timer = 0, CG_timer = 0, GC_timer = 0;
    
    int    loop = 0;
    int    i, j, index;
    int   *newClusterSize;
    float  delta = 0, *dev_delta_ptr;
    
    /* Transposed arrays for coalesced access */
    float **dimObjects  = (float**) calloc_2d(numCoords, numObjs, sizeof(float));
    float **dimClusters = (float**) calloc_2d(numCoords, numClusters, sizeof(float));
    float **newClusters = (float**) calloc_2d(numCoords, numClusters, sizeof(float));
    
    float *deviceObjects;
    float *deviceClusters;
    int   *deviceMembership;

    printf("\n|-----------Transpose GPU Kmeans------------|\n\n");

    /* Transpose objects from [numObjs][numCoords] to [numCoords][numObjs] */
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

    /* Initialize membership[] */
    for (i = 0; i < numObjs; i++) membership[i] = -1;

    newClusterSize = (int*) calloc(numClusters, sizeof(int));
    assert(newClusterSize != NULL);

    timing = wtime() - timing;
    printf("t_alloc: %lf ms\n\n", 1000*timing);
    timing = wtime();

    const unsigned int numThreadsPerClusterBlock = (numObjs > blockSize) ? blockSize : numObjs;
    const unsigned int numClusterBlocks = (numObjs + numThreadsPerClusterBlock - 1) / numThreadsPerClusterBlock;
    const unsigned int clusterBlockSharedDataSize = numThreadsPerClusterBlock * sizeof(int);

    checkCuda(cudaMalloc(&deviceObjects, numObjs * numCoords * sizeof(float)));
    checkCuda(cudaMalloc(&deviceClusters, numClusters * numCoords * sizeof(float)));
    checkCuda(cudaMalloc(&deviceMembership, numObjs * sizeof(int)));
    checkCuda(cudaMalloc(&dev_delta_ptr, sizeof(float)));
    
    timing = wtime() - timing;
    printf("t_alloc_gpu: %lf ms\n\n", 1000*timing);
    timing = wtime();

    /* Copy transposed objects (pointer to first element) */
    checkCuda(cudaMemcpy(deviceObjects, dimObjects[0],
              numObjs * numCoords * sizeof(float), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(deviceMembership, membership,
              numObjs * sizeof(int), cudaMemcpyHostToDevice));
    
    timing = wtime() - timing;
    printf("t_get_gpu: %lf ms\n\n", 1000*timing);
    timing = wtime();

    do {
        timing_internal = wtime();

        tmp_timer = wtime();
        
        checkCuda(cudaMemcpy(deviceClusters, dimClusters[0], 
                  numClusters * numCoords * sizeof(float), cudaMemcpyHostToDevice));
        checkCuda(cudaMemset(dev_delta_ptr, 0, sizeof(float)));
        
        tmp_timer = wtime() - tmp_timer;
        CG_timer += tmp_timer;

        tmp_timer = wtime();
        
        find_nearest_cluster<<<numClusterBlocks, numThreadsPerClusterBlock, clusterBlockSharedDataSize>>>
            (numCoords, numObjs, numClusters,
             deviceObjects, deviceClusters, deviceMembership, dev_delta_ptr);

        cudaDeviceSynchronize(); 
        checkLastCudaError();
        
        tmp_timer = wtime() - tmp_timer;
        G_timer += tmp_timer;

        tmp_timer = wtime();
        
        checkCuda(cudaMemcpy(membership, deviceMembership, 
                  numObjs * sizeof(int), cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(&delta, dev_delta_ptr, 
                  sizeof(float), cudaMemcpyDeviceToHost));
        
        tmp_timer = wtime() - tmp_timer;
        GC_timer += tmp_timer;

        /* CPU part: Update cluster centers */
        tmp_timer = wtime();
        
        for (i = 0; i < numObjs; i++) {
            index = membership[i];
            newClusterSize[index]++;
            for (j = 0; j < numCoords; j++)
                newClusters[j][index] += objects[i * numCoords + j];
        }

        /* Average and update dimClusters (transposed format) */
        for (i = 0; i < numClusters; i++) {
            for (j = 0; j < numCoords; j++) {
                if (newClusterSize[i] > 0)
                    dimClusters[j][i] = newClusters[j][i] / newClusterSize[i];
                newClusters[j][i] = 0.0;
            }
            newClusterSize[i] = 0;
        }

        delta /= numObjs;
        loop++;
        
        tmp_timer = wtime() - tmp_timer;
        C_timer += tmp_timer;

        timing_internal = wtime() - timing_internal;
        if (timing_internal < timer_min) timer_min = timing_internal;
        if (timing_internal > timer_max) timer_max = timing_internal;
        
    } while (delta > threshold && loop < loop_threshold);

    /* Convert dimClusters back to original layout for output */
    for (i = 0; i < numClusters; i++) {
        for (j = 0; j < numCoords; j++) {
            clusters[i * numCoords + j] = dimClusters[j][i];
        }
    }

    timing = wtime() - timing;
    printf("nloops = %d  : total = %lf ms\n\t-> t_loop_avg = %lf ms\n\t-> t_loop_min = %lf ms\n\t-> t_loop_max = %lf ms\n\n|-------------------------------------------|\n",
           loop, 1000*timing, 1000*timing/loop, 1000*timer_min, 1000*timer_max);
    printf("t_GPU->CPU = %lf ms\n", 1000*CG_timer);
    printf("t_CPU->GPU = %lf ms\n", 1000*GC_timer);
    printf("t_GPU = %lf ms\n", 1000*G_timer);
    printf("t_CPU = %lf ms\n", 1000*C_timer);

    char outfile_name[1024] = {0};
    sprintf(outfile_name, "Execution_logs/Sz-%ld_Coo-%d_Cl-%d.csv", 
            numObjs*numCoords*sizeof(float)/(1024*1024), numCoords, numClusters);
    FILE* fp = fopen(outfile_name, "a+");
    if(fp) {
        fprintf(fp, "%s,%d,%lf,%lf,%lf\n", "Transpose", blockSize, timing/loop, timer_min, timer_max);
        fclose(fp);
    }

    checkCuda(cudaFree(deviceObjects));
    checkCuda(cudaFree(deviceClusters));
    checkCuda(cudaFree(deviceMembership));
    checkCuda(cudaFree(dev_delta_ptr));

    free(dimObjects[0]);
    free(dimObjects);
    free(dimClusters[0]);
    free(dimClusters);
    free(newClusters[0]);
    free(newClusters);
    free(newClusterSize);

    return;
}
