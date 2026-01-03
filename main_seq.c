/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*   File:         main_seq.c                                                 */
/*   Description:  Main driver for Sequential K-means                         */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <float.h>

#include "kmeans.h"
#include "alloc.h"

/* Global variables */
int      _debug;

static void usage(char *argv0) {
    char *help =
        "Usage: %s [options]\n\n"
        "Options:\n"
        "    -s size         : Number of objects (in K, e.g., -s 1024 means 1024*1024 objects)\n"
        "    -n numCoords    : Number of coordinates (dimensions)\n"
        "    -c numClusters  : Number of clusters\n"
        "    -l loop_limit   : Maximum number of iterations\n"
        "    -t threshold    : Convergence threshold (default: 0.001)\n"
        "    -d              : Enable debug mode\n"
        "    -h              : Print this help message\n";
    fprintf(stderr, help, argv0);
    exit(-1);
}

int main(int argc, char **argv) {
    int     opt;
    int     numClusters = 16;
    int     numCoords = 16;
    long    numObjs = 1024 * 1024;
    long    loop_threshold = 10;
    float   threshold = 0.001;
    
    int    *membership;
    float  *objects;
    float  *clusters;
    double  timing;

    _debug = 0;

    while ((opt = getopt(argc, argv, "s:n:c:l:t:dh")) != EOF) {
        switch (opt) {
            case 's': numObjs = atol(optarg) * 1024; break;
            case 'n': numCoords = atoi(optarg); break;
            case 'c': numClusters = atoi(optarg); break;
            case 'l': loop_threshold = atol(optarg); break;
            case 't': threshold = atof(optarg); break;
            case 'd': _debug = 1; break;
            case 'h':
            default: usage(argv[0]);
        }
    }

    printf("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n\n");
    printf("dataset_size = %.2f MB    numObjs = %ld    numCoords = %d    numClusters = %d\n",
           numObjs * numCoords * sizeof(float) / (1024.0 * 1024.0), numObjs, numCoords, numClusters);

    /* Allocate memory */
    objects    = (float*) malloc(numObjs * numCoords * sizeof(float));
    clusters   = (float*) malloc(numClusters * numCoords * sizeof(float));
    membership = (int*)   malloc(numObjs * sizeof(int));
    
    if (objects == NULL || clusters == NULL || membership == NULL) {
        fprintf(stderr, "Failed to allocate memory\n");
        exit(1);
    }

    /* Generate random data */
    srand(42);
    for (long i = 0; i < numObjs; i++) {
        for (int j = 0; j < numCoords; j++) {
            objects[i * numCoords + j] = (float)(rand() % 100) / 10.0f;
        }
    }

    /* Initialize clusters */
    for (int i = 0; i < numClusters; i++) {
        for (int j = 0; j < numCoords; j++) {
            clusters[i * numCoords + j] = objects[i * numCoords + j];
        }
    }

    /* Run K-means */
    timing = wtime();
    kmeans_seq(objects, numCoords, numObjs, numClusters, threshold, 
               loop_threshold, membership, clusters);
    timing = wtime() - timing;

    printf("\nFinal cluster centers:\n");
    for (int i = 0; i < numClusters; i++) {
        printf("clusters[%d] = ", i);
        for (int j = 0; j < numCoords; j++)
            printf("%6.2f ", clusters[i * numCoords + j]);
        printf("\n");
    }

    free(objects);
    free(clusters);
    free(membership);

    return 0;
}
