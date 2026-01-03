#ifndef ALLOC_H
#define ALLOC_H

#include <stdlib.h>
#include <string.h>

/* Allocate 2D array as contiguous memory */
static inline void** calloc_2d(int dim1, int dim2, size_t elem_size) {
    void **array = (void**) malloc(dim1 * sizeof(void*));
    if (array == NULL) return NULL;
    
    void *data = calloc(dim1 * dim2, elem_size);
    if (data == NULL) {
        free(array);
        return NULL;
    }
    
    for (int i = 0; i < dim1; i++) {
        array[i] = (char*)data + i * dim2 * elem_size;
    }
    
    return array;
}

#endif /* ALLOC_H */
