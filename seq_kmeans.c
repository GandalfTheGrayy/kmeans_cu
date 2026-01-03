/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*   File:         seq_kmeans.c                                               */
/*   Description:  Sequential implementation of K-means clustering            */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include "kmeans.h"
#include "alloc.h"

/* Square of Euclidean distance */
inline static
float euclid_dist_2(int numCoords,
                    float *coord1,
                    float *coord2)
{
    int i;
    float ans = 0.0;

    for (i = 0; i < numCoords; i++)
        ans += (coord1[i] - coord2[i]) * (coord1[i] - coord2[i]);

    return ans;
}

/* Find index of nearest cluster center for an object */
inline static
int find_nearest_cluster(int numClusters,
                         int numCoords,
                         float *object,
                         float *clusters)
{
    int index = 0;
    int i;
    float dist, min_dist;

    min_dist = euclid_dist_2(numCoords, object, clusters);

    for (i = 1; i < numClusters; i++) {
        dist = euclid_dist_2(numCoords, object, &clusters[i * numCoords]);
        if (dist < min_dist) {
            min_dist = dist;
            index    = i;
        }
    }

    return index;
}

/* Sequential K-means */
void kmeans_seq(float *objects,      /* in: [numObjs][numCoords] */
                int     numCoords,    /* no. features */
                int     numObjs,      /* no. objects */
                int     numClusters,  /* no. clusters */
                float   threshold,    /* convergence threshold */
                long    loop_threshold,
                int    *membership,   /* out: [numObjs] */
                float  *clusters)     /* out: [numClusters][numCoords] */
{
    double timing = wtime(), timing_internal, timer_min = 1e42, timer_max = 0;
    
    int    i, j, index, loop = 0;
    int   *newClusterSize;
    float  delta;
    float **newClusters;

    printf("\n|-------------Sequential Kmeans-------------|\n\n");

    /* Allocate space for counting membership changes */
    newClusterSize = (int*) calloc(numClusters, sizeof(int));
    assert(newClusterSize != NULL);

    newClusters = (float**) calloc_2d(numClusters, numCoords, sizeof(float));

    /* Initialize membership */
    for (i = 0; i < numObjs; i++)
        membership[i] = -1;

    timing = wtime() - timing;
    printf("t_alloc: %lf ms\n\n", 1000*timing);
    timing = wtime();

    do {
        timing_internal = wtime();
        delta = 0.0;

        for (i = 0; i < numObjs; i++) {
            /* Find nearest cluster center */
            index = find_nearest_cluster(numClusters, numCoords, 
                                        &objects[i * numCoords], clusters);

            /* Update delta if membership changed */
            if (membership[i] != index)
                delta += 1.0;
            
            membership[i] = index;

            /* Update cluster center accumulators */
            newClusterSize[index]++;
            for (j = 0; j < numCoords; j++)
                newClusters[index][j] += objects[i * numCoords + j];
        }

        /* Average and update cluster centers */
        for (i = 0; i < numClusters; i++) {
            for (j = 0; j < numCoords; j++) {
                if (newClusterSize[i] > 0)
                    clusters[i * numCoords + j] = newClusters[i][j] / newClusterSize[i];
                newClusters[i][j] = 0.0;
            }
            newClusterSize[i] = 0;
        }

        delta /= numObjs;
        loop++;

        timing_internal = wtime() - timing_internal;
        if (timing_internal < timer_min) timer_min = timing_internal;
        if (timing_internal > timer_max) timer_max = timing_internal;

    } while (delta > threshold && loop < loop_threshold);

    timing = wtime() - timing;
    printf("nloops = %d  : total = %lf ms\n\t-> t_loop_avg = %lf ms\n\t-> t_loop_min = %lf ms\n\t-> t_loop_max = %lf ms\n\n|-------------------------------------------|\n",
           loop, 1000*timing, 1000*timing/loop, 1000*timer_min, 1000*timer_max);

    char outfile_name[1024] = {0};
    sprintf(outfile_name, "Execution_logs/Sz-%ld_Coo-%d_Cl-%d.csv", 
            numObjs*numCoords*sizeof(float)/(1024*1024), numCoords, numClusters);
    FILE* fp = fopen(outfile_name, "a+");
    if(fp) {
        fprintf(fp, "%s,%d,%lf,%lf,%lf\n", "Sequential", 0, timing/loop, timer_min, timer_max);
        fclose(fp);
    }

    free(newClusters[0]);
    free(newClusters);
    free(newClusterSize);

    return;
}
