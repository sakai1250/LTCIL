#!/bin/bash
bash main.sh DGR 0 cifar100 ltio 50 11
bash main.sh DGR 0 cifar100 ltio 10 10
bash main.sh DGR 0 cifar100 lt 50 11
bash main.sh DGR 0 cifar100 lt 10 10

bash main.sh DGR 0 imagenet_subset ltio 50 11
bash main.sh DGR 0 imagenet_subset ltio 10 10
bash main.sh DGR 0 imagenet_subset lt 50 11
bash main.sh DGR 0 imagenet_subset lt 10 10

# bash main.sh DGR 0 Food101 ltio 50 11
# bash main.sh DGR 0 Food101 ltio 10 10
bash main.sh DGR 0 Food101 lt 50 11
bash main.sh DGR 0 Food101 lt 10 10