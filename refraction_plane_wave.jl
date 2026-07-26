# ============================================================
#  波動方程式：屈折率の異なる境界への平面波の斜め入射と屈折波
#
#  【想定する波の種類】2次元スカラー波（最も計算コストが小さい）
#      ∂²u/∂t² = c(x)² ∇²u ,   c(x) = c₀ / n(x)
#    ・未知数が u(x,y,t) の 1 成分のみ。偏光(ベクトル2成分)や
#      P-SV 連成のような連立が不要 → 最小コスト。
#    ・音波(圧力 p), SH弾性波(変位 u_z), TE電磁波(E_z),
#      線形長波(水位 η) はすべて同じ式に帰着する。
#      津波(線形長波)では c = √(gH) なので
#        屈折率  n = c₀/c = √(H₀/H)      ← 水深変化が屈折率に対応
#
#  【解法】時間調和 u(x,y,t) = Re[ U(x,y) e^{-iωt} ] を仮定して
#      Helmholtz 方程式   ∇²U + n(x)² k₀² U = 0
#    を平面波の重ね合わせで「厳密に」解く。
#    境界 x=0 における U と ∂U/∂x の連続条件から
#      ・位相整合(y方向波数の保存) → n₁ sinθ₁ = n₂ sinθ₂  (Snellの法則)
#      ・振幅条件                  → 反射係数 r, 透過係数 t (Fresnel)
#    が「仮定ではなく導出結果として」出てくる。
#    数値解法(FDTD等)と違い時間発展ループが無いので計算量は
#    グリッド点数 × 指数関数評価のみ。
#
#  【配置】 x < 0 : 媒質1 (屈折率 n₁)   x > 0 : 媒質2 (屈折率 n₂)
#          境界は x = 0 の鉛直線。入射角 θ は境界法線(x軸)から測る。
#
#  実行:  julia refraction_plane_wave.jl
# ============================================================

using Plots
using Printf

gr()

# 注意: GR バックエンドは日本語グリフと下付き文字(₀₁₂)を描画できない（豆腐になる）。
#       そのため「図中のラベルは ASCII + ギリシャ文字」、
#       「コンソール出力は日本語」という分担にしている。
#       図中も日本語にしたい場合は別バックエンド(CairoMakie 等)が必要。


# ============================================================
# 1. パラメータ（ここだけを書き換えれば良い）
# ============================================================

const λ0     = 1.0     # 基準波長 [m]（n=1 の媒質での波長）
const n1     = 1.0     # 媒質1（入射側, x<0）の屈折率
const n2     = 1.5     # 媒質2（透過側, x>0）の屈折率
const θ1_deg = 35.0    # 入射角 [deg]（境界法線 = x軸 から測る）
const A      = 1.0     # 入射波の振幅

# 描画設定
const Lx_λ   = 8.0     # 描画領域の x 幅（λ0 単位）
const Ly_λ   = 8.0     # 描画領域の y 幅（λ0 単位）
const ppw    = 24      # 最短波長あたりの描画点数（解像度）
const N_max  = 1200    # グリッド点数の上限（計算コストの歯止め）

const OUTDIR = @__DIR__


# ============================================================
# 2. 境界条件から Snell の法則と Fresnel 係数を導く
# ============================================================
"""
    solve_interface(λ0, n1, n2, θ1)

境界 x=0 における U と ∂U/∂x の連続条件を解き、
波数・反射係数 r・透過係数 t を返す。

- ky (境界に平行な波数成分) は両媒質で共通 → これが Snell の法則そのもの
- k2x が純虚数になる場合は全反射（媒質2 側はエバネッセント波）
"""
function solve_interface(λ0, n1, n2, θ1)
    k0 = 2π / λ0
    k1 = n1 * k0
    k2 = n2 * k0

    ky  = k1 * sin(θ1)          # 境界に平行な成分：保存される
    k1x = k1 * cos(θ1)          # 入射波の法線方向成分

    # 媒質2 側の法線方向波数。k2² < ky² なら虚数（全反射・エバネッセント）
    # Julia の sqrt(Complex) は Im ≥ 0 を返すので x>0 で減衰する枝が選ばれる
    k2x = sqrt(Complex(k2^2 - ky^2))

    # U 連続:            1 + r = t
    # ∂U/∂x 連続:  ik1x(1 - r) = i k2x t
    r = (k1x - k2x) / (k1x + k2x)
    t = 2k1x / (k1x + k2x)

    return (; k0, k1, k2, ky, k1x, k2x, r, t)
end


"""
    field(x, y, s)

位置 (x,y) における複素振幅 U を返す。
  x < 0 : 入射波 + 反射波（両者の干渉で定在波模様ができる）
  x ≥ 0 : 屈折(透過)波
"""
function field(x, y, s)
    if x < 0
        return A * (exp(im * (s.k1x * x + s.ky * y)) +
                    s.r * exp(im * (-s.k1x * x + s.ky * y)))
    else
        return A * s.t * exp(im * (s.k2x * x + s.ky * y))
    end
end


# ============================================================
# 3. グリッド上で場を評価
# ============================================================
function build_field(s)
    λ_min = λ0 / max(n1, n2)            # 最短波長で解像度を決める
    d     = λ_min / ppw

    Lx = Lx_λ * λ0
    Ly = Ly_λ * λ0
    Nx = min(N_max, ceil(Int, Lx / d))
    Ny = min(N_max, ceil(Int, Ly / d))

    xs = range(-Lx / 2, Lx / 2, length = Nx)
    ys = range(-Ly / 2, Ly / 2, length = Ny)

    # U[j, i] : j が y 方向、i が x 方向（Plots の heatmap の並びに合わせる）
    U = Matrix{ComplexF64}(undef, Ny, Nx)
    @inbounds for i in eachindex(xs), j in eachindex(ys)
        U[j, i] = field(xs[i], ys[j], s)
    end

    return xs, ys, U
end


# ============================================================
# 4. 作図
# ============================================================
"""
入射・反射・屈折の各光線（波数ベクトルの向き）を矢印で重ね描きする。
"""
function draw_rays!(plt, θ1, θ2, has_transmission)
    L = 2.2 * λ0   # 矢印の長さ

    # 入射波：左下から原点へ向かう（方向 (cosθ1, sinθ1)）
    plot!(plt, [-L * cos(θ1), 0.0] ./ λ0, [-L * sin(θ1), 0.0] ./ λ0,
          lc = :black, lw = 2.5, arrow = :arrow, label = "")
    annotate!(plt, -L * cos(θ1) / λ0 - 0.15, -L * sin(θ1) / λ0 - 0.30,
              text("incident", 9, :black, :left))

    # 反射波：原点から左上へ（方向 (-cosθ1, sinθ1)）
    plot!(plt, [0.0, -L * cos(θ1)] ./ λ0, [0.0, L * sin(θ1)] ./ λ0,
          lc = :black, lw = 2.0, ls = :dash, arrow = :arrow, label = "")
    annotate!(plt, -L * cos(θ1) / λ0 - 0.15, L * sin(θ1) / λ0 + 0.30,
              text("reflected", 9, :black, :left))

    # 屈折波：原点から右へ（方向 (cosθ2, sinθ2)）
    if has_transmission
        plot!(plt, [0.0, L * cos(θ2)] ./ λ0, [0.0, L * sin(θ2)] ./ λ0,
              lc = :black, lw = 2.5, arrow = :arrow, label = "")
        annotate!(plt, L * cos(θ2) / λ0 + 0.10, L * sin(θ2) / λ0 + 0.30,
                  text("refracted", 9, :black, :left))
    end

    # 境界法線（破線）と境界線
    plot!(plt, [-1.2, 1.2], [0.0, 0.0], lc = :gray70, lw = 1.0,
          ls = :dot, label = "")
    vline!(plt, [0.0], lc = :white, lw = 2.0, label = "")
end


function make_plot(xs, ys, U, s, θ1, θ2, has_transmission; phase = 0.0)
    u = real.(U .* exp(-im * phase))
    cmax = A * max(1 + abs(s.r), abs(s.t))

    title = @sprintf("λ0=%.2f m,  n1=%.2f -> n2=%.2f,  θ1=%.1f°  =>  θ2=%s",
                     λ0, n1, n2, rad2deg(θ1),
                     has_transmission ? @sprintf("%.1f°", rad2deg(θ2)) :
                                        "total internal reflection")

    plt = heatmap(xs ./ λ0, ys ./ λ0, u;
                  c = cgrad(:RdBu, rev = true),
                  clims = (-cmax, cmax),
                  aspect_ratio = :equal,
                  xlabel = "x / λ0", ylabel = "y / λ0",
                  title = title, titlefontsize = 10,
                  colorbar_title = "u",
                  size = (900, 760),
                  xlims = (first(xs) / λ0, last(xs) / λ0),
                  ylims = (first(ys) / λ0, last(ys) / λ0))

    draw_rays!(plt, θ1, θ2, has_transmission)

    # 媒質のラベル
    xl = first(xs) / λ0
    xr = last(xs) / λ0
    yt = last(ys) / λ0
    annotate!(plt, xl + 0.25, yt - 0.35,
              text(@sprintf("medium 1:  n1=%.2f\nλ1=%.3f m", n1, λ0 / n1),
                   9, :black, :left))
    annotate!(plt, xr - 0.25, yt - 0.35,
              text(@sprintf("medium 2:  n2=%.2f\nλ2=%.3f m", n2, λ0 / n2),
                   9, :black, :right))
    return plt
end


# ============================================================
# 5. メイン
# ============================================================
function main()
    θ1 = deg2rad(θ1_deg)
    s  = solve_interface(λ0, n1, n2, θ1)

    sinθ2 = n1 * sin(θ1) / n2
    has_transmission = abs(sinθ2) <= 1.0
    θ2 = has_transmission ? asin(sinθ2) : NaN

    # --- 導出結果の表示 ---
    println("="^58)
    println(" 平面波の斜め入射（2次元スカラー波・Helmholtz 厳密解）")
    println("="^58)
    @printf("  基準波長 λ₀     : %.4f m\n", λ0)
    @printf("  媒質1  n₁ = %.3f   λ₁ = λ₀/n₁ = %.4f m\n", n1, λ0 / n1)
    @printf("  媒質2  n₂ = %.3f   λ₂ = λ₀/n₂ = %.4f m\n", n2, λ0 / n2)
    @printf("  入射角 θ₁       : %.3f deg\n", θ1_deg)
    println("-"^58)
    println("  境界条件（U と ∂U/∂x の連続）から導かれる結果:")
    @printf("    境界に平行な波数 ky = %.5f  (両媒質で共通 = Snellの法則)\n", s.ky)
    if has_transmission
        @printf("    屈折角 θ₂       : %.3f deg   [n₁sinθ₁ = n₂sinθ₂]\n",
                rad2deg(θ2))
    else
        @printf("    屈折角 θ₂       : 全反射（sinθ₂ = %.3f > 1）\n", sinθ2)
        @printf("    臨界角          : %.3f deg\n", rad2deg(asin(n2 / n1)))
        @printf("    エバネッセント波の減衰長 1/κ = %.4f m\n", 1 / imag(s.k2x))
    end
    @printf("    反射係数 r      : %.4f %+.4fi   |r| = %.4f\n",
            real(s.r), imag(s.r), abs(s.r))
    @printf("    透過係数 t      : %.4f %+.4fi   |t| = %.4f\n",
            real(s.t), imag(s.t), abs(s.t))

    # エネルギー保存の検算（数値解でないので誤差は丸め誤差のみ）
    R = abs2(s.r)
    T = real(s.k2x) / s.k1x * abs2(s.t)
    @printf("    エネルギー検算  : R = %.6f, T = %.6f, R+T = %.6f\n", R, T, R + T)
    println("="^58)

    # --- 場の計算 ---
    xs, ys, U = build_field(s)
    @printf("  グリッド: %d × %d 点\n", length(xs), length(ys))

    # --- 静止画（t=0 のスナップショット）---
    plt = make_plot(xs, ys, U, s, θ1, θ2, has_transmission; phase = 0.0)
    png_path = joinpath(OUTDIR, "refraction_snapshot.png")
    savefig(plt, png_path)
    println("  静止画を保存: ", png_path)

    # --- アニメーション（1周期分の位相を回す）---
    nframes = 48
    anim = @animate for k in 0:(nframes - 1)
        φ = 2π * k / nframes
        make_plot(xs, ys, U, s, θ1, θ2, has_transmission; phase = φ)
    end
    gif_path = joinpath(OUTDIR, "refraction_anim.gif")
    gif(anim, gif_path, fps = 20)
    println("  アニメを保存: ", gif_path)

    return nothing
end

main()
