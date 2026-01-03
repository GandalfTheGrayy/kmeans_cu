#!/bin/bash

## Give the Job a descriptive name
#PBS -N make_kmeans

## Output and error files
#PBS -o make_kmeans.out
#PBS -e make_kmeans.err

## How many machines should we get?
#PBS -l nodes=silver1:ppn=40

## How long should the job run for?
#PBS -l walltime=00:05:00

## Start
cd $PBS_O_WORKDIR

echo "Compiling K-means implementations..."
make clean
make all

echo "Compilation complete!"
ls -la kmeans_*
