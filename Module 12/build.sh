#!/usr/bin/env bash
# Build the Adding Years HRV Engine -> bin/hrv_engine
#
#   ./build.sh            optimized build
#   ./build.sh --debug    -O0 -g build
#   ./build.sh --clean    remove bin/ first
#
# Finds OpenCL automatically (system packages, the CUDA toolkit, or macOS).
# Overrides: CXX=clang++  OPENCL_INCLUDE=/dir/with/CL  OPENCL_LIB=/dir/with/libOpenCL.so
# On Google Colab run ./colab_setup.sh once first.
set -euo pipefail
cd "$(dirname "$0")"

OPT_FLAGS="-O2"
for arg in "$@"; do
    case "$arg" in
        --debug) OPT_FLAGS="-O0 -g" ;;
        --clean) rm -rf bin ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "build.sh: unknown option '$arg'" >&2; exit 2 ;;
    esac
done
mkdir -p bin

CUDA_DIRS="${CUDA_HOME:-} ${CUDA_PATH:-} /usr/local/cuda /opt/cuda"
INC_FLAGS=""
LIB_FLAGS=""
EXTRA=""

if [ "$(uname -s)" = "Darwin" ]; then
    CXX="${CXX:-c++}"
    LIBS="-framework OpenCL"
    EXTRA="-Wno-deprecated-declarations"   # Apple marks OpenCL deprecated
else
    CXX="${CXX:-g++}"
    LIBS="-lOpenCL"

    # --- headers: CL/cl.h ---
    has_header() { echo '#include <CL/cl.h>' | "$CXX" $1 -x c++ -E - >/dev/null 2>&1; }
    if [ -n "${OPENCL_INCLUDE:-}" ]; then
        INC_FLAGS="-I$OPENCL_INCLUDE"
    elif ! has_header ""; then
        for d in $CUDA_DIRS; do
            if [ -f "$d/include/CL/cl.h" ]; then INC_FLAGS="-I$d/include"; break; fi
        done
    fi
    if ! has_header "$INC_FLAGS"; then
        echo "error: OpenCL headers (CL/cl.h) not found." >&2
        echo "  Ubuntu/Debian/Colab: sudo apt install opencl-headers ocl-icd-opencl-dev" >&2
        echo "  (on Colab just run ./colab_setup.sh), or set OPENCL_INCLUDE=/path/to/include" >&2
        exit 1
    fi

    # --- library: libOpenCL ---
    links() { echo 'int main(){return 0;}' | "$CXX" -x c++ - -x none -o bin/.linktest $1 $2 >/dev/null 2>&1; }
    if [ -n "${OPENCL_LIB:-}" ]; then
        LIB_FLAGS="-L$OPENCL_LIB -Wl,-rpath,$OPENCL_LIB"
    elif ! links "" "$LIBS"; then
        for d in $CUDA_DIRS; do
            if [ -e "$d/lib64/libOpenCL.so" ]; then LIB_FLAGS="-L$d/lib64 -Wl,-rpath,$d/lib64"; break; fi
        done
        # runtime-only installs ship libOpenCL.so.1 without the dev symlink
        if [ -z "$LIB_FLAGS" ] && command -v ldconfig >/dev/null 2>&1; then
            so="$(ldconfig -p | awk '/libOpenCL\.so\.1 /{print $NF; exit}')"
            if [ -n "$so" ]; then LIBS="$so"; fi
        fi
    fi
    if ! links "$LIB_FLAGS" "$LIBS"; then
        echo "error: cannot link against libOpenCL." >&2
        echo "  Ubuntu/Debian/Colab: sudo apt install ocl-icd-opencl-dev, or set OPENCL_LIB=/dir" >&2
        exit 1
    fi
    rm -f bin/.linktest
fi

echo "==> Compiler : $CXX ($("$CXX" --version | head -n1))"
echo "==> OpenCL   : ${INC_FLAGS:-system headers}  ${LIB_FLAGS} ${LIBS}"

# Optional offline syntax check of the kernels. The real compile happens at
# runtime in clBuildProgram, so this only warns.
if command -v clang >/dev/null 2>&1; then
    if clang -x cl -cl-std=CL1.2 -Xclang -finclude-default-header -fsyntax-only kernels/hrv.cl 2>/dev/null; then
        echo "==> Kernels  : kernels/hrv.cl passes an offline OpenCL C 1.2 syntax check (clang)"
    else
        echo "==> Kernels  : warning: clang's offline check reported issues (the driver compiles at runtime)"
    fi
fi

# shellcheck disable=SC2086
"$CXX" -std=c++17 $OPT_FLAGS -Wall -Wextra $EXTRA $INC_FLAGS \
    src/main.cpp src/cl_utils.cpp src/hrv_model.cpp \
    -o bin/hrv_engine $LIB_FLAGS $LIBS

# The program loads its kernels at runtime from hrv.cl next to the executable
cp kernels/hrv.cl bin/hrv.cl
echo "==> Built    : bin/hrv_engine   (try ./run.sh --help)"
