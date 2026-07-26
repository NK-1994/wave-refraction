#!/bin/zsh
# 5 ケースの GIF を生成する。
# 各ケースで、開口長 (= 2*src_trunc*w0/cosθ1) が吸収層に入らないよう
# W_beam / Ly_λ / y_src_λ を個別に調整している。
set -e
SP="$(cd "$(dirname "$0")" && pwd)"
WR="/Users/keisuke_nakashi/Library/CloudStorage/GoogleDrive-krmbd.group@gmail.com/マイドライブ/tsunami/wave_refraction"
SRC="$WR/refraction_beam_fdtd.jl"
OUT="$WR/gifs"
mkdir -p "$OUT" "$SP/gifrun"

run_case () {
  name=$1; shift
  workdir="$SP/gifrun/$name"
  mkdir -p "$workdir"
  cp "$SRC" "$workdir/case.jl"
  for expr in "$@"; do
    sed -i '' -e "$expr" "$workdir/case.jl"
  done
  echo "=== $name ==="
  ( cd "$workdir" && julia case.jl 2>&1 | grep -v "glyph missing" \
      | grep -E "入射角|媒質1  n|媒質2  n|Snell|格子 |逆算|警告" )
  cp "$workdir/refraction_beam.gif" "$OUT/${name}.gif"
}

# 1) 入射角 25°（浅い）
run_case "theta25" \
  's/^const θ1_deg = 35.0/const θ1_deg = 25.0/' \
  's/^const Ly_λ       = 24.0/const Ly_λ       = 26.0/' \
  's/^const y_src_λ    = -5.0/const y_src_λ    = -4.0/' \
  's/^const x_int_frac = 0.40/const x_int_frac = 0.45/' \
  's/^const probe_b_λ = 4.5/const probe_b_λ = 3.5/'

# 2) 入射角 35°（基準・現行設定）
run_case "theta35"

# 3) 入射角 50°（深い）— 開口が長くなるのでビームを細くする
run_case "theta50" \
  's/^const θ1_deg = 35.0/const θ1_deg = 50.0/' \
  's/^const W_beam = 5.0/const W_beam = 4.0/' \
  's/^const Ly_λ       = 24.0/const Ly_λ       = 32.0/' \
  's/^const y_src_λ    = -8.0/const y_src_λ    = -8.0/' \
  's/^const y_src_λ    = -5.0/const y_src_λ    = -8.0/' \
  's/^const T_end_T0 = 28.0/const T_end_T0 = 32.0/'

# 4) 全反射（n1=1.5 → n2=1.0、臨界角 41.8° に対し 60° 入射）
run_case "tir60" \
  's/^const n1     = 1.0/const n1     = 1.5/' \
  's/^const n2     = 1.5/const n2     = 1.0/' \
  's/^const θ1_deg = 35.0/const θ1_deg = 60.0/' \
  's/^const W_beam = 5.0/const W_beam = 3.0/' \
  's/^const Ly_λ       = 24.0/const Ly_λ       = 30.0/' \
  's/^const y_src_λ    = -5.0/const y_src_λ    = -7.0/' \
  's/^const T_end_T0 = 28.0/const T_end_T0 = 32.0/'

# 5) 短波長（領域を λ0 単位で 1.5 倍 = 波長を 2/3 にしたのと等価）
run_case "shortwave" \
  's/^const Lx_λ       = 14.0/const Lx_λ       = 21.0/' \
  's/^const Ly_λ       = 24.0/const Ly_λ       = 36.0/' \
  's/^const W_beam = 5.0/const W_beam = 7.5/' \
  's/^const y_src_λ    = -5.0/const y_src_λ    = -7.5/' \
  's/^const T_end_T0 = 28.0/const T_end_T0 = 42.0/' \
  's/^const probe_b_λ = 4.5/const probe_b_λ = 6.0/'

echo "--- 完了 ---"
ls -la "$OUT"
