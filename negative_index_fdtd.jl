# ============================================================
#  負の屈折率スラブへの斜め入射 — 2次元 TM Maxwell FDTD
#  （電気・磁気ともに Lorentz 分散、ADE 法。ω_res=0 で Drude に一致）
#
#  【なぜスカラー波では駄目か】
#    スカラー波方程式 ∂²u/∂t² = c²∇²u に入るのは c² = c₀²/n² だけで、
#    n の符号が式に現れない。n = -1.5 と n = +1.5 が完全に同じ結果になる。
#    負の屈折率には ε<0 と μ<0 が同時に必要で、これは電場と磁場を別々に
#    持つ1階系（Maxwell 方程式）でないと書けない。
#    さらに負の屈折率は必然的に分散性なので（無分散の n<0 は因果律に反する）、
#    ε(ω), μ(ω) の補助微分方程式（ADE）が要る。
#
#  【支配方程式】規格化単位 ε₀ = μ₀ = c₀ = 1、2次元 TM（Ez, Hx, Hy）
#      ∂Hx/∂t = -∂Ez/∂y - ∂Mx/∂t
#      ∂Hy/∂t =  ∂Ez/∂x - ∂My/∂t
#      ∂Ez/∂t =  ∂Hy/∂x - ∂Hx/∂y - ∂Pz/∂t
#    補助方程式（Lorentz、電気・磁気で共通の係数）
#      ∂²P/∂t² + 2δ ∂P/∂t + ω_res² P = S E
#      ∂²M/∂t² + 2δ ∂M/∂t + ω_res² M = S H
#    これは ε(ω) = μ(ω) = 1 + S/(ω_res² - 2iδω - ω²) に対応する。
#    ω_res = 0 とすると Drude（S = ωp², δ = γ/2）に厳密に一致するので、
#    1つの実装で Lorentz と Drude の両方を扱える。
#
#  【設計方針】
#    ・ε(ω) = μ(ω) に揃える。するとインピーダンス Z = √(μ/ε) = 1 が
#      真空と一致し、**界面反射がゼロ**になる。絵が単純になり、界面の
#      表面モードによる数値発散も起きにくい。
#    ・スラブは計算領域の内部に完全に収め、吸収境界に触れさせない。
#    ・|n| ≈ 1 では波長が真空と同じなので、格子の細分は不要。
#
#  【Drude と Lorentz の重要な違い】
#    Drude は ε = 1 - ωp²/ω²、n_g = 1 + ωp²/ω² なので、
#    n = -1 を課すと n_g = 3 が自動的に決まってしまう（自由度が1つしかない）。
#    Lorentz は共鳴周波数 ω_res という自由度が増えるため、n = -1 を保った
#    まま n_g を大きくできる。共鳴に近いほど群速度が遅く、スラブ内外に
#    エネルギーが溜まって見える。先行研究（Ansys）の絵はこの領域にある。
#
#  【期待される結果】
#    ビームはスラブ内で法線の「同じ側」に折れ曲がり（負の屈折）、
#    スラブを出ると元の向きに戻る。軌跡は Z 字型になる。
#    瞬時場のアニメでは、スラブ内で**位相がエネルギーと逆向きに進む**。
#
#  実行:  julia negative_index_fdtd.jl
# ============================================================

using Plots
using Printf

gr()

# 注意: GR は日本語グリフと下付き文字を描画できないため、
#       図中ラベルは ASCII + ギリシャ文字、コンソール出力は日本語とする。


# ============================================================
# 1. パラメータ
# ============================================================

# --- 物理 ---
const λ0     = 1.0     # 真空中の動作波長（規格化: c₀ = 1, T₀ = 1）
const c0     = 1.0
const A      = 1.0     # 波源の振幅

# ------------------------------------------------------------
# 材料モデル（電気・磁気に共通、ε = μ に揃える → Z = 1、界面無反射）
#
#     ε(ω) = μ(ω) = 1 + S / (ω_res² - 2iδω - ω²)
#
#   ・Lorentz : ω_res > 0、S = Δε·ω_res²
#   ・Drude   : ω_res = 0 とすると ε = 1 - S/(ω² + 2iδω) となり、
#              S = ωp²、δ = γ/2 の Drude モデルに厳密に一致する。
#   → 1つの式・1つの ADE で両方を扱える。
#
# PRESET でパラメータ一式を選ぶ。
#   :ansys   … 先行研究（Ansys Lumerical の bulk metamaterial 例）の再現。
#              Δε = Δμ = 1, ωe = ωm = 2e15, δ = 1e13, λ = 761 nm を
#              規格化したもの（ω_res/ω = 0.808, δ/ω = 0.00404）。→ n = -0.88
#   :ansys_n1 … 上と同じ材料・配置のまま、動作周波数だけを
#              ω_res/ω = √(2/3) = 0.8165 に合わせて Re(n) = -1 にしたもの。
#              屈折角が入射角の鏡像（-45°）になり、Z 字が左右対称になる。
#              共鳴に近づくので吸収は増える（51.5% → 55.1%）。
#   :drude   … Drude 版（n = -1, n_g = 3）。ω_res = 0。
# ------------------------------------------------------------
const PRESET = :ansys_n1

const ω_ref = 2π / λ0        # 動作角周波数（規格化単位）

const ω_res, S_mat, δ_mat, θ1_deg, d_slab_λ, W_beam, Lx_λ, Ly_λ,
      y_src_λ, x_slab1_λ, T_end_T0, ppw_pre =
    PRESET === :ansys    ? (0.808 * ω_ref, 1.0 * (0.808 * ω_ref)^2,
                            0.00404 * ω_ref, 45.0, 2.63, 3.0,
                            14.0, 26.0, -5.0, 5.0, 80.0, 30) :
    PRESET === :ansys_n1 ? (0.8165 * ω_ref, 1.0 * (0.8165 * ω_ref)^2,
                            0.00404 * ω_ref, 45.0, 2.63, 3.0,
                            14.0, 26.0, -5.0, 5.0, 80.0, 30) :
    PRESET === :drude    ? (0.0, 2.0 * ω_ref^2, 0.005 * ω_ref,
                            35.0, 3.0, 5.0, 16.0, 24.0, -6.0, 5.0, 50.0, 40) :
    error("PRESET は :ansys / :ansys_n1 / :drude のいずれか")

# --- ビーム（波源）---
const src_trunc = 2.0    # 開口の打ち切り半径 / w0

# --- 数値 ---
const ppw      = ppw_pre # 1波長あたりの格子点数（|n|≈1 なので真空基準でよい）
                         #  ε = μ なので理論上は界面無反射だが、Yee 格子では
                         #  Ez と Hy の材料境界が半セルずれるため離散化由来の
                         #  反射が残る。これは 1 次収束（ppw を倍にすると半減）:
                         #    ppw=20 → |r| = 0.35,  ppw=40 → |r| = 0.14
                         #  検証4 の反射率で確認できる。
const CFL      = 0.4     # dt = CFL * dx / c₀
                         #   2次元 Yee の安定限界は dt ≤ dx/(c√2) ≈ 0.707 dx/c。
                         #   分散媒質では余裕を取る。
const n_ramp   = 6.0     # 波源の立ち上がり [T0]
                         #   n = -1 は単一周波数でしか成立しないので、
                         #   鮮明な負屈折を見たいときは長く（10〜20）、
                         #   波頭の伝播を見たいときは短く（2〜3）する。

# --- 吸収層（厚みは必ず波長基準。セル数固定にしてはいけない）---
const sponge_λ    = 3.0
const sponge_damp = 0.10

# --- 周波数領域モニタ ---
const n_dft_T0 = 8.0

# --- 出力 ---
const n_frames  = 300    # GIF のフレーム数（多いほど時間分解能が上がる）
const gif_fps   = 8      # GIF の再生フレームレート
                         #   再生時間 = n_frames / gif_fps 秒。
                         #   群速度が遅い媒質では、界面にエネルギーが溜まる
                         #   過程がゆっくり進むので、fps を下げて見やすくする。
const plot_skip = 2
# 描画範囲 [λ0]。nothing なら計算領域全体。界面付近を拡大したいときに使う。
const plot_xlim = nothing      # 例: (4.0, 8.0)
const plot_ylim = nothing      # 例: (-5.0, 5.0)
const plot_size = (860, 980)
const OUTDIR    = @__DIR__


# ============================================================
# 2. 派生量と材料定数
# ============================================================
const θ1  = deg2rad(θ1_deg)
const T0  = λ0 / c0
const ω   = 2π / T0

"""
    permittivity(w)

角周波数 w における ε（= μ）。ε = μ なので n = √(εμ) = ε、Z = √(μ/ε) = 1。
"""
permittivity(w) = 1 + S_mat / (ω_res^2 - 2im * δ_mat * w - w^2)

const ε_slab = permittivity(ω)
const μ_slab = ε_slab
const n_slab = ε_slab              # ε = μ のとき √(εμ) = ε
const Z_slab = 1.0 + 0.0im
const n_re   = real(n_slab)

"""
群屈折率 n_g = Re[d(ωn)/dω]。数値微分で求める。
これが大きいほど群速度が遅く、スラブ内にエネルギーが溜まって見える。
"""
function group_index()
    h = 1e-4 * ω
    f(w) = w * real(permittivity(w))
    return (f(ω + h) - f(ω - h)) / (2h)
end
const n_g = group_index()

# 負屈折の理論値。n_re < 0 なら θ2 も負（法線の同じ側に折れる）
const sinθ2 = sin(θ1) / n_re
const θ2 = abs(sinθ2) <= 1 ? asin(sinθ2) : NaN


# ============================================================
# 3. 格子・材料分布・波源
# ============================================================
function build_grid()
    dx = λ0 / ppw
    Lx, Ly = Lx_λ * λ0, Ly_λ * λ0
    Nx = round(Int, Lx / dx) + 1
    Ny = round(Int, Ly / dx) + 1
    xs = range(0.0, Lx, length = Nx)
    ys = range(-Ly / 2, Ly / 2, length = Ny)

    x_s1 = x_slab1_λ * λ0
    x_s2 = x_s1 + d_slab_λ * λ0

    # Yee 格子の配置に合わせて、成分ごとに材料の有無を決める
    #   Ez, Pz, Hx, Mx : x = xs[i]        （整数ノード）
    #   Hy, My         : x = xs[i] + dx/2 （半格子ずれ）
    #
    # 注意: 境界セルで S を平均（半分重み）してはいけない。
    #   Drude で S = 2ω² のとき半分にすると、その節点だけ ε = 0 という
    #   病的な層（epsilon-near-zero）ができ、結果が壊れる。実際に試して悪化した。
    in_slab(x) = (x >= x_s1) && (x <= x_s2)
    S_int  = [in_slab(x)          ? S_mat : 0.0 for x in xs]
    S_half = [in_slab(x + dx / 2) ? S_mat : 0.0 for x in xs]

    # 吸収層（右・上・下のみ）。
    #  左端は波源があるので入れてはいけない。入れると、射出直後のビームが
    #  吸収層を通過する間に桁で減衰してしまう（実際にこのバグがあった）。
    #  左端は Mur 吸収境界に任せる。
    sponge_cells = round(Int, sponge_λ * λ0 / dx)
    damp = ones(Float64, Ny, Nx)
    @inbounds for i in 1:Nx, j in 1:Ny
        d = min(Nx - i, j - 1, Ny - j)
        if d < sponge_cells
            damp[j, i] = 1.0 - sponge_damp * ((sponge_cells - d) / sponge_cells)^2
        end
    end

    # 波源の開口（ガウシアン、位相傾斜で θ1 方向に射出）
    y_src = y_src_λ * λ0
    w0    = W_beam * λ0 / 2
    wsrc  = zeros(Float64, Ny)
    @inbounds for j in 1:Ny
        r = (ys[j] - y_src) * cos(θ1)
        wsrc[j] = abs(r) <= src_trunc * w0 ? exp(-(r / w0)^2) : 0.0
    end
    return (; dx, Nx, Ny, xs, ys, x_s1, x_s2, S_int, S_half,
              damp, wsrc, y_src, w0)
end


@inline function drive(y, t, y_src)
    τ = t - (y - y_src) * sin(θ1) / c0
    τ <= 0 && return 0.0
    env = τ < n_ramp * T0 ? 0.5 * (1 - cos(π * τ / (n_ramp * T0))) : 1.0
    return A * env * sin(ω * τ)
end


# ============================================================
# 4. 描画
# ============================================================
xlim_used() = plot_xlim === nothing ? (0.0, Lx_λ) : plot_xlim
ylim_used() = plot_ylim === nothing ? (-Ly_λ / 2, Ly_λ / 2) : plot_ylim

"""理論的な光線経路（Z 字）を返す。"""
function ray_path(g)
    y0 = g.y_src
    y1 = y0 + g.x_s1 * tan(θ1)                     # スラブ入口
    y2 = isnan(θ2) ? y1 : y1 + (g.x_s2 - g.x_s1) * tan(θ2)  # スラブ出口
    y3 = y2 + (last(g.xs) - g.x_s2) * tan(θ1)      # 領域右端
    return ([0.0, g.x_s1, g.x_s2, last(g.xs)] ./ λ0,
            [y0, y1, y2, y3] ./ λ0)
end

function make_frame(g, Ez, t; clim)
    sk = plot_skip
    ttl = @sprintf("t = %5.1f T0   |   n = %.3f %+.3fi,  Z = 1,  θ1 = %.1f°,  d = %.1f λ0",
                   t / T0, real(n_slab), imag(n_slab), θ1_deg, d_slab_λ)
    plt = heatmap(g.xs[1:sk:end] ./ λ0, g.ys[1:sk:end] ./ λ0,
                  (@view Ez[1:sk:end, 1:sk:end]);
                  c = cgrad(:RdBu, rev = true), clims = (-clim, clim),
                  aspect_ratio = :equal,
                  xlabel = "x / λ0", ylabel = "y / λ0",
                  title = ttl, titlefontsize = 9,
                  colorbar_title = "Ez", size = plot_size,
                  xlims = xlim_used(), ylims = ylim_used())
    vline!(plt, [g.x_s1 / λ0, g.x_s2 / λ0], lc = :black, lw = 1.5, label = "")
    rx, ry = ray_path(g)
    plot!(plt, rx, ry, lc = :gray30, ls = :dash, lw = 1.2, label = "")
    annotate!(plt, (g.x_s1 + g.x_s2) / 2 / λ0, Ly_λ / 2 - 0.8,
              text(@sprintf("n = %.2f", real(n_slab)), 9, :black, :center))
    return plt
end


# ============================================================
# 5. 時間発展（Yee + ADE Drude）
# ============================================================
function run()
    g = build_grid()
    Nx, Ny, dx = g.Nx, g.Ny, g.dx
    dt = CFL * dx / c0
    nsteps = ceil(Int, T_end_T0 * T0 / dt)
    save_every = max(1, nsteps ÷ n_frames)
    n_dft_start = max(1, nsteps - round(Int, n_dft_T0 * T0 / dt))

    println("="^68)
    println(" 負の屈折率スラブへの斜め入射（2次元 TM Maxwell + Lorentz, ADE）")
    println("="^68)
    @printf("  PRESET = :%s\n", PRESET)
    @printf("  波長 λ₀ = %.3f,  周期 T₀ = %.3f,  ω = %.5f\n", λ0, T0, ω)
    @printf("  材料: ε = μ = 1 + S/(ω_res² - 2iδω - ω²)\n")
    @printf("        S = %.4f,  ω_res = %.5f (= %.4f ω),  δ = %.5f (= %.5f ω)\n",
            S_mat, ω_res, ω_res / ω, δ_mat, δ_mat / ω)
    println("-"^68)
    @printf("  ε = %.4f %+.4fi\n", real(ε_slab), imag(ε_slab))
    @printf("  μ = %.4f %+.4fi   （ε = μ に揃えてあるので Z = 1、界面反射ゼロ）\n",
            real(μ_slab), imag(μ_slab))
    @printf("  n = %.4f %+.4fi\n", real(n_slab), imag(n_slab))
    @printf("  群屈折率 n_g = %.3f   → 群速度 = c/%.2f\n", n_g, n_g)
    @printf("  スラブ通過に要する時間 = %.1f T₀（真空なら %.1f T₀）\n",
            n_g * d_slab_λ / cos(abs(isnan(θ2) ? θ1 : θ2)),
            d_slab_λ / cos(θ1))
    # スラブ通過での振幅減衰 exp(-2π Im(n) d / λ0)
    @printf("  スラブ通過での振幅 = %.3f （吸収 %.1f %%）\n",
            exp(-2π * imag(n_slab) * d_slab_λ),
            100 * (1 - exp(-2π * imag(n_slab) * d_slab_λ)))
    println("-"^68)
    @printf("  入射角 θ₁ = %.2f deg\n", θ1_deg)
    if isnan(θ2)
        println("  屈折角 θ₂ : 全反射")
    else
        @printf("  屈折角 θ₂ = %.3f deg  ", rad2deg(θ2))
        println(θ2 < 0 ? "（負 = 法線の同じ側 → 負の屈折）" : "（正 = 通常の屈折）")
    end
    @printf("  スラブ: x = %.2f 〜 %.2f λ₀ (厚さ %.2f λ₀)\n",
            g.x_s1 / λ0, g.x_s2 / λ0, d_slab_λ)
    println("-"^68)
    @printf("  格子 %d × %d,  dx = %.5f (1波長 %d 点),  dt = %.5f,  %d ステップ\n",
            Nx, Ny, dx, ppw, dt, nsteps)
    @printf("  ω_res·dt = %.4f （材料共鳴の時間分解。1 より十分小さいこと）\n",
            ω_res * dt)
    println("="^68)

    # --- 場 ---
    Ez = zeros(Float64, Ny, Nx)
    Hx = zeros(Float64, Ny, Nx)   # (i, j+1/2)。j = 1..Ny-1 を使う
    Hy = zeros(Float64, Ny, Nx)   # (i+1/2, j)。i = 1..Nx-1 を使う
    # 分極 P（電気）と磁化 M（磁気）。2階の ADE なので 2 時刻分を持つ。
    Pz, Pz_p = zeros(Float64, Ny, Nx), zeros(Float64, Ny, Nx)
    Mx, Mx_p = zeros(Float64, Ny, Nx), zeros(Float64, Ny, Nx)
    My, My_p = zeros(Float64, Ny, Nx), zeros(Float64, Ny, Nx)
    Ez_old = zeros(Float64, Ny, Nx)
    Udft = zeros(ComplexF64, Ny, Nx)

    # Lorentz ADE の係数（中心差分）
    #   ∂²P/∂t² + 2δ ∂P/∂t + ω_res² P = S E
    #   → P^{n+1} = C1 P^n + C2 P^{n-1} + C3[i] E^n
    a  = 1 / dt^2 + δ_mat / dt
    C1 = (2 / dt^2 - ω_res^2) / a
    C2 = (δ_mat / dt - 1 / dt^2) / a
    C3_int  = [s / a for s in g.S_int]
    C3_half = [s / a for s in g.S_half]

    mur = (c0 * dt - dx) / (c0 * dt + dx)
    clim = 0.6 * A
    anim = Animation()
    n_dft = 0

    t_start = time()
    for n in 1:nsteps
        t = n * dt
        copyto!(Ez_old, Ez)

        # --- 磁化 M を n-1/2 → n+1/2 に更新（H は n-1/2 を保持）---
        #     ∂H/∂t = -∇×E - ∂M/∂t なので、H の更新に ΔM を使う
        @inbounds for i in 1:Nx
            cx = C3_int[i]; cy = C3_half[i]
            (cx == 0.0 && cy == 0.0) && continue
            for j in 1:Ny
                mx = C1 * Mx[j, i] + C2 * Mx_p[j, i] + cx * Hx[j, i]
                Mx_p[j, i] = Mx[j, i]; Mx[j, i] = mx
                my = C1 * My[j, i] + C2 * My_p[j, i] + cy * Hy[j, i]
                My_p[j, i] = My[j, i]; My[j, i] = my
            end
        end

        # --- H を n-1/2 → n+1/2 ---
        @inbounds for i in 1:Nx
            for j in 1:(Ny - 1)
                Hx[j, i] += -dt * (Ez[j + 1, i] - Ez[j, i]) / dx -
                            (Mx[j, i] - Mx_p[j, i])
            end
        end
        @inbounds for i in 1:(Nx - 1)
            for j in 1:Ny
                Hy[j, i] += dt * (Ez[j, i + 1] - Ez[j, i]) / dx -
                            (My[j, i] - My_p[j, i])
            end
        end

        # --- 分極 P を n → n+1 に更新 ---
        @inbounds for i in 1:Nx
            c = C3_int[i]
            c == 0.0 && continue
            for j in 1:Ny
                p = C1 * Pz[j, i] + C2 * Pz_p[j, i] + c * Ez[j, i]
                Pz_p[j, i] = Pz[j, i]; Pz[j, i] = p
            end
        end

        # --- Ez を n → n+1 （∂E/∂t = ∇×H - ∂P/∂t）---
        @inbounds for i in 2:(Nx - 1)
            for j in 2:(Ny - 1)
                Ez[j, i] += dt * ((Hy[j, i] - Hy[j, i - 1]) / dx -
                                  (Hx[j, i] - Hx[j - 1, i]) / dx) -
                            (Pz[j, i] - Pz_p[j, i])
            end
        end

        # --- 1次 Mur 吸収境界（Ez）---
        @inbounds for j in 2:(Ny - 1)
            Ez[j, 1]  = Ez_old[j, 2]      + mur * (Ez[j, 2]      - Ez_old[j, 1])
            Ez[j, Nx] = Ez_old[j, Nx - 1] + mur * (Ez[j, Nx - 1] - Ez_old[j, Nx])
        end
        @inbounds for i in 1:Nx
            Ez[1, i]  = Ez_old[2, i]      + mur * (Ez[2, i]      - Ez_old[1, i])
            Ez[Ny, i] = Ez_old[Ny - 1, i] + mur * (Ez[Ny - 1, i] - Ez_old[Ny, i])
        end

        # --- 波源（左端の開口）---
        @inbounds for j in 1:Ny
            w = g.wsrc[j]
            w == 0.0 && continue
            Ez[j, 1] = w * drive(g.ys[j], t, g.y_src) + (1.0 - w) * Ez[j, 1]
        end

        # --- 吸収層 ---
        @inbounds for k in eachindex(Ez)
            d = g.damp[k]
            Ez[k] *= d; Hx[k] *= d; Hy[k] *= d
        end

        # --- 発散検知（負屈折率媒質では起こりうる）---
        if n % 200 == 0
            m = maximum(abs, Ez)
            if !isfinite(m) || m > 1e3 * A
                @printf("  [中断] ステップ %d で発散しました（max|Ez| = %.3e）。\n", n, m)
                println("         δ_mat を大きくするか CFL を下げてください。")
                return nothing
            end
        end

        # --- 周波数領域モニタ ---
        if n >= n_dft_start
            e = cis(ω * t)
            @inbounds for k in eachindex(Udft)
                Udft[k] += Ez[k] * e
            end
            n_dft += 1
        end

        if n % save_every == 0
            frame(anim, make_frame(g, Ez, t; clim = clim))
        end
    end
    @printf("  計算時間: %.1f s\n", time() - t_start)
    Udft .*= 2 / max(n_dft, 1)

    gif_path = joinpath(OUTDIR, "negative_index.gif")
    gif(anim, gif_path, fps = gif_fps)
    println("  アニメを保存: ", gif_path)

    savefig(make_frame(g, Ez, nsteps * dt; clim = clim),
            joinpath(OUTDIR, "negative_index_snapshot.png"))

    sk = plot_skip
    I = abs2.(Udft)
    plt_I = heatmap(g.xs[1:sk:end] ./ λ0, g.ys[1:sk:end] ./ λ0,
                    (@view I[1:sk:end, 1:sk:end]) ./ maximum(I);
                    c = :inferno, clims = (0, 1), aspect_ratio = :equal,
                    xlabel = "x / λ0", ylabel = "y / λ0",
                    title = "frequency-domain intensity |Ez|^2  (normalized)",
                    titlefontsize = 10, size = plot_size,
                    xlims = xlim_used(), ylims = ylim_used())
    vline!(plt_I, [g.x_s1 / λ0, g.x_s2 / λ0], lc = :white, lw = 1.5, label = "")
    rx, ry = ray_path(g)
    plot!(plt_I, rx, ry, lc = :white, ls = :dash, lw = 1.0, label = "")
    savefig(plt_I, joinpath(OUTDIR, "negative_index_intensity.png"))
    println("  強度マップを保存: ", joinpath(OUTDIR, "negative_index_intensity.png"))

    verify(g, Udft, I)
    return nothing
end


# ============================================================
# 6. 検証
# ============================================================
"""
位相勾配から波数成分を測る。

  ky : 界面で保存される（負屈折でも同じ）
  kx : 負の屈折率媒質では**符号が反転**する。これが負屈折の決定的な証拠。
"""
function verify(g, U, I)
    dx = g.dx
    k0 = 2π / λ0

    kgrad(i_range, j_range, dir) = begin
        num = 0.0; den = 0.0
        @inbounds for i in i_range, j in j_range
            w = abs2(U[j, i])
            den += w
            num += w * (dir === :y ? angle(U[j + 1, i] * conj(U[j, i]))
                                   : angle(U[j, i + 1] * conj(U[j, i])))
        end
        den <= 0 ? NaN : num / den / dx
    end

    icol(x) = argmin(abs.(g.xs .- x))
    i_in   = icol(g.x_s1 - 1.5 * λ0)                  # スラブ手前（真空）
    i_mid  = icol((g.x_s1 + g.x_s2) / 2)              # スラブ内部
    i_out  = icol(g.x_s2 + 1.5 * λ0)                  # スラブ後（真空）
    band   = (i_mid - round(Int, 0.5 * λ0 / dx)):(i_mid + round(Int, 0.5 * λ0 / dx))

    ky_in  = kgrad(i_in:i_in,   1:(g.Ny - 1), :y)
    ky_mid = kgrad(band,        1:(g.Ny - 1), :y)
    ky_out = kgrad(i_out:i_out, 1:(g.Ny - 1), :y)
    kx_in  = kgrad((i_in - 5):(i_in + 5),   1:g.Ny, :x)
    kx_mid = kgrad(band,                    1:g.Ny, :x)
    kx_out = kgrad((i_out - 5):(i_out + 5), 1:g.Ny, :x)

    ky_th = k0 * sin(θ1)
    kx_th = k0 * cos(θ1)

    println("-"^68)
    println("  【検証1】ky（界面で保存される量）")
    @printf("    理論 k₀sinθ₁ = %+.5f\n", ky_th)
    @printf("    スラブ手前   = %+.5f  (誤差 %+.2f %%)\n",
            ky_in, 100 * (ky_in - ky_th) / ky_th)
    @printf("    スラブ内部   = %+.5f  (誤差 %+.2f %%)\n",
            ky_mid, 100 * (ky_mid - ky_th) / ky_th)
    @printf("    スラブ後     = %+.5f  (誤差 %+.2f %%)\n",
            ky_out, 100 * (ky_out - ky_th) / ky_th)
    println("-"^68)
    println("  【検証2】kx（負屈折なら**スラブ内で符号が反転**する）")
    @printf("    理論 真空 k₀cosθ₁ = %+.5f,  スラブ内 n·k₀cosθ₂ = %+.5f\n",
            kx_th, n_re * k0 * cos(θ2))
    @printf("    スラブ手前 = %+.5f\n", kx_in)
    @printf("    スラブ内部 = %+.5f   ← %s\n", kx_mid,
            kx_mid < 0 ? "負！ 位相が -x 方向に進む = 負の屈折" : "正（負屈折になっていない）")
    @printf("    スラブ後   = %+.5f\n", kx_out)
    println("-"^68)
    # ε = μ なら理論上は無反射。スラブ手前の真空で、複素場を
    # kx = +k₀cosθ₁（入射）と -k₀cosθ₁（反射）に射影して比を取る。
    kx0 = k0 * cos(θ1)
    i_a = icol(g.x_s1 - 3.0 * λ0)
    i_b = icol(g.x_s1 - 0.5 * λ0)
    Sp = 0.0im; Sm = 0.0im
    @inbounds for j in 1:g.Ny, i in i_a:i_b
        ph = kx0 * g.xs[i]
        Sp += U[j, i] * cis(-ph)
        Sm += U[j, i] * cis(+ph)
    end
    R = abs2(Sm) / abs2(Sp)
    println("  【検証4】スラブ手前の真空での反射率（ε = μ なら理論値 0）")
    @printf("    振幅反射率 |r| = %.4f,  強度反射率 R = %.4f\n", sqrt(R), R)
    println("-"^68)
    println("  【検証3】ビーム重心の軌跡（Z 字になれば負屈折）")
    for xq in 1.0:1.5:(Lx_λ - 1.5)
        i = icol(xq * λ0)
        col = @view I[:, i]
        thr = 0.25 * maximum(col)
        w = [c >= thr ? c : 0.0 for c in col]
        s = sum(w)
        yc = s <= 0 ? NaN : sum(w .* g.ys) / s
        zone = g.xs[i] < g.x_s1 ? "真空" : (g.xs[i] <= g.x_s2 ? "スラブ" : "真空 ")
        @printf("    x = %5.2f λ₀ [%s] : y_c = %+7.3f λ₀\n", xq, zone, yc / λ0)
    end
    println("-"^68)
end


run()
