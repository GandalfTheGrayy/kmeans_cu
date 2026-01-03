.KEEP_STATE:

OBJECT_DIR = ObjectDir
HELPER_DIR = helper_functions

CPP        = g++
NVCC       = /usr/local/cuda-11.4/bin/nvcc

# Enable VALIDATE to check results against sequential execution
# VALIDATE_FLAG=-DVALIDATE
VALIDATE_FLAG=

CFLAGS    = -O3 -I$(HELPER_DIR) -I. $(VALIDATE_FLAG)
NVCCFLAGS = $(CFLAGS) --ptxas-options=-v -arch=sm_35 \
-gencode=arch=compute_35,code=sm_35

LDFLAGS =
LIBS    =

SEQ_HELP_OBJ  = $(OBJECT_DIR)/main_seq.o $(OBJECT_DIR)/file_io.o $(OBJECT_DIR)/util.o 
CUDA_HELP_OBJ = $(OBJECT_DIR)/main_gpu.o $(OBJECT_DIR)/file_io.o $(OBJECT_DIR)/util.o $(OBJECT_DIR)/error.o $(OBJECT_DIR)/alloc.o $(OBJECT_DIR)/seq_kmeans.o

all: kmeans_seq kmeans_cuda_naive kmeans_cuda_transpose kmeans_cuda_shared kmeans_cuda_all_gpu

#---------------------------------------------------------------------

kmeans_seq: $(OBJECT_DIR)/seq_kmeans.o $(SEQ_HELP_OBJ)
	$(CPP) $(CFLAGS) $^ -o $@ $(LDFLAGS)

kmeans_cuda_naive: $(OBJECT_DIR)/cuda_kmeans_naive.o $(CUDA_HELP_OBJ)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS) 

kmeans_cuda_transpose: $(OBJECT_DIR)/cuda_kmeans_transpose.o $(CUDA_HELP_OBJ)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS) 
		
kmeans_cuda_shared: $(OBJECT_DIR)/cuda_kmeans_shared.o $(CUDA_HELP_OBJ)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS) 

kmeans_cuda_all_gpu: $(OBJECT_DIR)/cuda_kmeans_all_gpu.o $(CUDA_HELP_OBJ)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS) 


$(OBJECT_DIR)/cuda_kmeans_naive.o: cuda_kmeans_naive.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
		
$(OBJECT_DIR)/cuda_kmeans_transpose.o: cuda_kmeans_transpose.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJECT_DIR)/cuda_kmeans_shared.o: cuda_kmeans_shared.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJECT_DIR)/cuda_kmeans_all_gpu.o: cuda_kmeans_all_gpu.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJECT_DIR)/main_gpu.o: main_gpu.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
				
$(OBJECT_DIR)/main_seq.o: main_seq.c
	$(CPP) $(CFLAGS) -c $< -o $@

$(OBJECT_DIR)/seq_kmeans.o: seq_kmeans.c
	$(CPP) $(CFLAGS) -c $< -o $@

$(OBJECT_DIR)/file_io.o: $(HELPER_DIR)/file_io.c
	$(CPP) $(CFLAGS) -c $< -o $@

$(OBJECT_DIR)/error.o: $(HELPER_DIR)/error.c
	$(CPP) $(CFLAGS) -c $< -o $@

$(OBJECT_DIR)/alloc.o: $(HELPER_DIR)/alloc.c
	$(CPP) $(CFLAGS) -c $< -o $@
		
$(OBJECT_DIR)/util.o: $(HELPER_DIR)/util.c
	$(CPP) $(CFLAGS) -c $< -o $@

clean:
	rm -rf *.o -rf $(OBJECT_DIR)/*.o kmeans_seq kmeans_cuda_naive kmeans_cuda_transpose kmeans_cuda_shared kmeans_cuda_all_gpu
