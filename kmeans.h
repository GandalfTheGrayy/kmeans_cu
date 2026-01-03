#ifndef KMEANS_H
#define KMEANS_H

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>

/* Function prototypes */

/* Sequential K-means */
void kmeans_seq(float *objects,
                int     numCoords,
                int     numObjs,
                int     numClusters,
                float   threshold,
                long    loop_threshold,
                int    *membership,
                float  *clusters);

/* GPU K-means (implemented in different .cu files) */
void kmeans_gpu(float *objects,
                int     numCoords,
                int     numObjs,
                int     numClusters,
                float   threshold,
                long    loop_threshold,
                int    *membership,
                float  *clusters,
                int     blockSize);

/* Utility functions */
double wtime(void);

#endif /* KMEANS_H */
