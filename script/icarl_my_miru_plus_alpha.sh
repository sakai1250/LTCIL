#!/bin/bash
bash main.sh icarl_my_miru_plus_alpha 0 cifar100 ltio 50 11
bash main.sh icarl_my_miru_plus_alpha 0 cifar100 ltio 10 10
bash main.sh icarl_my_miru_plus_alpha 0 cifar100 lt 50 11
bash main.sh icarl_my_miru_plus_alpha 0 cifar100 lt 10 10

bash main.sh icarl_my_miru_plus_alpha 0 imagenet_subset ltio 50 11
bash main.sh icarl_my_miru_plus_alpha 0 imagenet_subset ltio 10 10
bash main.sh icarl_my_miru_plus_alpha 0 imagenet_subset lt 50 11
bash main.sh icarl_my_miru_plus_alpha 0 imagenet_subset lt 10 10

# bash main.sh icarl_my_miru_plus_alpha 0 Food101 ltio 50 11
# bash main.sh icarl_my_miru_plus_alpha 0 Food101 ltio 10 10
bash main.sh icarl_my_miru_plus_alpha 0 Food101 lt 50 11
bash main.sh icarl_my_miru_plus_alpha 0 Food101 lt 10 10