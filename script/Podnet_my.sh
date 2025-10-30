#!/bin/bash
bash main2.sh podnet_2stage_my 0 cifar100 ltio 5 20
# bash main.sh podnet_2stage_my 1 cifar100 ltio 10 10
bash main2.sh podnet_2stage_my 0 cifar100 lt 5 20
# bash main.sh podnet_2stage_my 1 cifar100 lt 10 10

bash main2.sh podnet_2stage_my 0 imagenet_subset ltio 5 20
# bash main.sh podnet_2stage_my 1 imagenet_subset ltio 10 10
bash main2.sh podnet_2stage_my 0 imagenet_subset lt 5 20
# bash main.sh podnet_2stage_my 1 imagenet_subset lt 10 10

# bash main.sh podnet_2stage_my 0 Food101 ltio 520
# bash main.sh podnet_2stage_my 1 Food101 ltio 10 10
bash main2.sh podnet_2stage_my 0 Food101 lt 5 20
# bash main2.sh podnet_2stage_my 0 Food101 lt 10 10