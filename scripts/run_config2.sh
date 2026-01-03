#!/bin/bash

## Give the Job a descriptive name
#PBS -N run_kmeans_config2

## Output and error files
#PBS -o run_config2.out
#PBS -e run_config2.err

## How many machines should we get?
#PBS -l nodes=silver1:ppn=40

## How long should the job run for?
#PBS -l walltime=00:20:00

## Start
cd $PBS_O_WORKDIR

# Configuration 2: {Size=1024, Coords=2, Clusters=64, Loops=10}
# This tests with fewer coordinates to analyze performance differences

SIZE=1024
COORDS=2
CLUSTERS=64
LOOPS=10

BLOCK_SIZES="32 48 64 128 238 512 1024"

echo "=============================================="
echo "Configuration 2: Size=$SIZE, Coords=$COORDS, Clusters=$CLUSTERS, Loops=$LOOPS"
echo "=============================================="

# Create/clear CSV file
LOGFILE="Execution_logs/config2_results.csv"
echo "Version,BlockSize,AvgLoopTime,MinLoopTime,MaxLoopTime,GPU_Time,Transfer_Time,CPU_Time" > $LOGFILE

# Run Sequential
echo ""
echo "Running Sequential version..."
./kmeans_seq -s $SIZE -n $COORDS -c $CLUSTERS -l $LOOPS

# Run GPU versions with different block sizes
for bs in $BLOCK_SIZES; do
    echo ""
    echo "----------------------------------------------"
    echo "Block size: $bs"
    echo "----------------------------------------------"
    
    echo "Running Naive..."
    ./kmeans_cuda_naive -s $SIZE -n $COORDS -c $CLUSTERS -l $LOOPS -b $bs
    
    echo "Running Transpose..."
    ./kmeans_cuda_transpose -s $SIZE -n $COORDS -c $CLUSTERS -l $LOOPS -b $bs
    
    echo "Running Shared..."
    ./kmeans_cuda_shared -s $SIZE -n $COORDS -c $CLUSTERS -l $LOOPS -b $bs
    
    echo "Running All-GPU..."
    ./kmeans_cuda_all_gpu -s $SIZE -n $COORDS -c $CLUSTERS -l $LOOPS -b $bs
done

echo ""
echo "=============================================="
echo "Configuration 2 benchmarks complete!"
echo "=============================================="
