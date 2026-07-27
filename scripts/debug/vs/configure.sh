#!/bin/bash

set -e

script_dir=$(dirname $0)
root_dir=$(realpath "$script_dir/../../..")

cmake -S "$root_dir" -B ./build/debug/vs -G "Visual Studio 18 2026" -A x64 -T "version=14.50"