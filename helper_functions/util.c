/* util.c - Utility functions */

#include <sys/time.h>
#include <stdlib.h>
#include "kmeans.h"

/* High-resolution timer */
double wtime(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec / 1000000.0;
}
