"""Host-check the real ND delivery template against original padded-load values.

The intrinsic model independently uses the descriptor's 32-byte units. This is
address/padding evidence, not device execution or synchronization validation.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

HEADER = r'''
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#define __aicore__
#define __cbuf__
#define __ubuf__
#define CEIL_DIV(a,b) (((a)+(b)-1)/(b))
#define INTRINSIC(name, ...) name(__VA_ARGS__)
#define REGISTER_L12UB(...)
#define REGISTER_L12UB_SUB1(...)
template<class T,int N> struct memref_t {
  T *allocated, *aligned;
  int64_t offset, sizes[N], strides[N];
};
static int expected_pitch;
static void copy_cbuf_to_ubuf(void *dst, void *src, bool,
    uint16_t rows, uint16_t blocks, uint16_t src_gap, uint16_t dst_gap) {
  assert((blocks+src_gap)*32 == expected_pitch);
  assert((blocks+dst_gap)*32 == expected_pitch);
  for (unsigned row=0; row<rows; ++row)
    std::memcpy(static_cast<char*>(dst)+row*(blocks+dst_gap)*32,
                static_cast<char*>(src)+row*(blocks+src_gap)*32, blocks*32);
}
'''
HARNESS = r'''
#include "template.cpp"
template<class T> void check(int rows, int cols, T pad) {
  constexpr int height=4, width=64, guard=32;
  std::vector<T> l1(height*width+guard, T(0xa55a));
  std::vector<T> ub(height*width+guard, T(0x1357));
  std::vector<T> expected=ub;
  if (rows<height || cols<width) {
    std::fill(ub.begin(),ub.begin()+height*width,pad);
    std::fill(expected.begin(),expected.begin()+height*width,pad);
  }
  for (int row=0; row<rows; ++row)
    for (int col=0; col<cols; ++col)
      expected[row*width+col]=l1[row*width+col]=T(100+row*width+col);
  // The compiler's live rectangle is rounded to the intrinsic's block width;
  // the template must preserve the allocated row pitch, not add a second ceil.
  const int unit=32/sizeof(T), rounded=(cols+unit-1)/unit*unit;
  memref_t<T,2> src={l1.data(),l1.data(),0,{rows,rounded},{width,1}};
  memref_t<T,2> dst={ub.data(),ub.data(),0,{rows,rounded},{width,1}};
  expected_pitch=width*sizeof(T);
  copy_cbuf_to_ub_2d_to_2d_core(&src,&dst);
  for (int row=0; row<rows; ++row)
    std::fill(ub.begin()+row*width+cols,ub.begin()+row*width+rounded,pad);
  assert(ub == expected); // includes untouched rows, columns and guard storage
}
int main() {
  for (int rows=0;rows<=4;++rows)
    for (int cols=0;cols<=64;++cols) {
      check<uint16_t>(rows,cols,0);
      check<uint16_t>(rows,cols,0x7fc0); // BF16 NaN bit pattern
      check<uint32_t>(rows,cols,0xc0500000); // FP32 -3.25 bit pattern
      check<uint32_t>(rows,cols,0x7fc00000); // NaN payload must be retained
    }
}
'''
with tempfile.TemporaryDirectory(prefix="l1-padding-template-") as tmp:
    root = pathlib.Path(tmp)
    (root / "DMA").mkdir()
    (root / "DMA/L12UB.h").write_text(HEADER)
    (root / "template.cpp").write_text(pathlib.Path(sys.argv[1]).read_text())
    (root / "test.cpp").write_text(HARNESS)
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise SystemExit("C++ compiler required for L1 padding regression")
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root),
                    str(root / "test.cpp"), "-o", str(root / "test")], check=True)
    subprocess.run([str(root / "test")], check=True)
print("L1 rectangular delivery preserves original padding for all tested tails")
