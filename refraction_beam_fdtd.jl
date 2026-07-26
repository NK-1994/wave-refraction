# ============================================================
#  有限幅ビーム（短冊状）の斜め入射と屈折
#  ── 2次元スカラー波の時間領域シミュレーション (FDTD)
#
#  【想定する波】refraction_plane_wave.jl と同じ 2次元スカラー波
#      ∂²u/∂t² = c(x)² ∇²u ,   c(x) = c₀ / n(x)
#    未知数が u(x,y,t) の 1 成分だけなので時間発展でも最小コスト。
#    津波(線形長波)に読み替える場合は n = c₀/c = √(H₀/H)。
#
#  【解析解版との違い】
#    refraction_plane_wave.jl : 時間調和を仮定した Helmholtz の厳密解。
#        無限に広がる平面波なので領域全体が波で埋まる。定常状態のみ。
#    このファイル              : 波動方程式を時間発展で直接解く。
#        有限幅の波源から波頭が立ち上がり、伝播 → 境界で反射・屈折
#        する過程がそのまま見える。
#
#  【数値スキーム】
#    空間: 2次中心差分 (5点ラプラシアン)
#    時間: 2次中心差分（リープフロッグ）
#      u^{n+1} = 2u^n - u^{n-1} + (c dt/dx)² ∇²u^n
#    安定条件: c dt/dx ≤ 1/√2 (2次元)
#
#  【波源】左端 x=0 の一部区間だけを駆動する「開口(アパーチャ)」。
#    開口に沿って位相を線形にずらす（フェーズドアレイと同じ原理）ことで
#    ビームを角度 θ₁ の方向に射出する。開口の窓関数を滑らかにして
#    余計な回折を抑え、時間包絡を緩やかに立ち上げて波頭を作る。
#
#  【境界】1次 Mur 吸収境界 + 右/上/下のスポンジ層で反射を抑制。
#
#  実行:  julia refraction_beam_fdtd.jl
# ============================================================

using Plots
using Printf

gr()

# 注意: GR は日本語グリフと下付き文字(₀₁₂)を描画できないため、
#       図中ラベルは ASCII + ギリシャ文字、コンソール出力は日本語とする。


# ============================================================
# 1. パラメータ（ここだけを書き換えれば良い）
# ============================================================

# --- 物理パラメータ ---
const λ0     = 1.0     # 基準波長 [m]（n=1 の媒質での波長）
const c0     = 1.0     # 基準の波速 [m/s]（n=1 の媒質での速さ）
const n1     = 1.0     # 媒質1（入射側, x < x_int）の屈折率
const n2     = 1.5     # 媒質2（透過側, x > x_int）の屈折率
const θ1_deg = 35.0    # 入射角 [deg]（境界法線 = x軸 から測る）
const A      = 1.0     # 波源の振幅
const W_beam = 5.0     # ビーム幅 [λ0]（伝播方向に垂直に測った短冊の幅）
                       #   有限幅ビームは必ず回折で広がる。発散半角は
                       #   おおよそ λ/W [rad]、コリメートを保てる距離
                       #   （レイリー長）は W²/λ 程度。
                       #   → 伝播距離 L に対し W ≫ √(λL) が短冊の条件。
                       #     現設定: W=5λ0, L≈16λ0 → √(λL)≈4λ0 なので概ね良好。

# --- 波源プロファイル（ガウシアンビーム）---
const z_focus_λ = Inf    # 波源からビームウエストまでの距離 [λ0]
                         #   Inf   : コリメート（開口位置がウエスト）
                         #   有限値: 開口に収束2次位相を掛けて、その距離に
                         #           ウエストを作る。境界面上に置きたい場合は
                         #           x_int/cos(θ1) を指定する。
                         #   ※ 絞るほど境界での footprint は小さくなるが、
                         #      その先の発散は速くなる（トレードオフ）。
const src_trunc = 2.0    # 開口の打ち切り半径 / w0。2.0 で振幅 e^-4 ≈ 1.8%。
                         #   大きくすると開口が長くなり領域を圧迫する。

# --- 計算領域 ---
const Lx_λ       = 14.0   # 領域の x 幅 [λ0]
const Ly_λ       = 24.0   # 領域の y 幅 [λ0]
const x_int_frac = 0.40   # 境界の x 位置（領域幅に対する割合）
const y_src_λ    = -5.0   # 波源（開口）の中心の y 位置 [λ0]
                          #   開口の y 方向の半長は
                          #     src_trunc * (W_beam/2) / cos(θ1)
                          #   になるので、スポンジ層にかからない位置に置くこと。

# --- 数値パラメータ ---
const ppw      = 20      # 最短波長あたりの格子点数（数値分散を抑える）
const CFL      = 0.5     # クーラン数（2次元の安定限界は 1/√2 ≈ 0.707）
const T_end_T0 = 28.0    # 総計算時間（周期 T0 単位）
const n_ramp   = 2.0     # 波源の立ち上がり時間（周期 T0 単位）→ 波頭の鋭さ

# --- 吸収層（スポンジ）---
#  重要: 厚みは必ず「波長」で指定する。セル数で固定すると、格子を細かく
#  したときに物理的な厚みが薄くなり、吸収が急峻になって反射が増える。
#  （実際にこのバグがあり、ppw を上げるほど屈折角の測定誤差が悪化していた。）
const sponge_λ    = 3.0   # 吸収層の厚み [λ0]
const sponge_damp = 0.10  # 最外セルでの1ステップあたりの減衰率

# --- 検証用のプローブ位置（境界からの距離 [λ0]）---
#  吸収層に入らない位置に置くこと。吸収層内ではビームが減衰して
#  重心がずれ、測定値が壊れる。
const probe_a_λ = 1.5
const probe_b_λ = 4.5

# --- 周波数領域モニタ ---
const n_dft_T0 = 8.0     # 走査 DFT を積算する周期数（末尾から数えて）
                         #   定常状態に達してからの区間である必要がある。

# --- 出力 ---
const n_frames  = 150    # GIF のフレーム数
const t_snap_T0 = 12.0   # 途中スナップショットを保存する時刻 [T0]
                         #   （波頭が境界に到達しつつある頃を選ぶとよい）
const plot_skip = 2      # 描画時の間引き（1 なら全格子点を描画）
const OUTDIR    = @__DIR__


# ============================================================
# 2. 派生量
# ============================================================
const θ1 = deg2rad(θ1_deg)
const c1 = c0 / n1
const c2 = c0 / n2
const T0 = λ0 / c0          # 周期（周波数は媒質によらず一定）
const ω  = 2π / T0

# Snell の法則による理論値
const sinθ2 = n1 * sin(θ1) / n2
const has_transmission = abs(sinθ2) <= 1.0
const θ2 = has_transmission ? asin(sinθ2) : NaN


"""
    build_grid()

格子・波速分布・スポンジ層・波源の窓関数を作る。
"""
function build_grid()
    λ_min = λ0 / max(n1, n2)
    dx    = λ_min / ppw

    Lx = Lx_λ * λ0
    Ly = Ly_λ * λ0
    Nx = round(Int, Lx / dx) + 1
    Ny = round(Int, Ly / dx) + 1

    xs = range(0.0, Lx, length = Nx)
    ys = range(-Ly / 2, Ly / 2, length = Ny)

    x_int = x_int_frac * Lx

    # 波速分布 c[j,i]（j が y、i が x：Plots の heatmap の並びに合わせる）
    c = Matrix{Float64}(undef, Ny, Nx)
    @inbounds for i in 1:Nx, j in 1:Ny
        c[j, i] = xs[i] < x_int ? c1 : c2
    end

    # スポンジ層（右・上・下のみ。左端は波源があるので Mur 境界に任せる）
    # 厚みは波長基準（sponge_λ）。セル数で固定してはいけない。
    sponge_cells = round(Int, sponge_λ * λ0 / dx)
    damp = ones(Float64, Ny, Nx)
    @inbounds for i in 1:Nx, j in 1:Ny
        d = min(Nx - i, j - 1, Ny - j)
        if d < sponge_cells
            damp[j, i] = 1.0 - sponge_damp * ((sponge_cells - d) / sponge_cells)^2
        end
    end

    # 波源の開口窓 wsrc[j]（ガウシアン）
    #   伝播方向に垂直な座標は r = (y - y_src) cos(θ1)。
    #   振幅プロファイル exp(-(r/w0)²) とし、W_beam を強度 1/e² 全幅
    #   （= 2 w0）と定義する。ガウシアンは角度スペクトルもガウシアンなので、
    #   窓の端で生じる回折サイドローブが cos² 窓より小さい。
    y_src   = y_src_λ * λ0
    w0      = W_beam * λ0 / 2
    aper    = 2 * src_trunc * w0 / cos(θ1)   # y 方向の開口長（打ち切り後）
    wsrc    = zeros(Float64, Ny)
    @inbounds for j in 1:Ny
        r = (ys[j] - y_src) * cos(θ1)
        wsrc[j] = abs(r) <= src_trunc * w0 ? exp(-(r / w0)^2) : 0.0
    end

    return (; dx, Nx, Ny, xs, ys, x_int, c, damp, wsrc, y_src, aper, w0)
end


"""
    drive(y, t, y_src)

波源（開口）上の位置 y、時刻 t での駆動関数。

  τ = t - (y - y_src) sinθ₁ / c₁  +  r² / (2 z_f c₁) ,   r = (y - y_src) cosθ₁

第2項（線形遅延）で射出方向を角度 θ₁ に傾ける（フェーズドアレイの原理
= 位相整合そのもの）。第3項（2次遅延）は収束位相で、開口から距離 z_f の
位置にビームウエストを作る。z_f = Inf ならこの項は 0 でコリメートビーム。

  ・2次項の由来: 開口上の横方向オフセット r から焦点までの光路長は
    √(z_f² + r²) ≈ z_f + r²/(2 z_f)。外側ほど道のりが長いので、
    その分だけ早く射出する（遅延が負になる）と焦点で同位相に揃う。

時間包絡は cos 型で緩やかに立ち上げ、これが「波頭」になる。
"""
@inline function drive(y, t, y_src)
    Δy = y - y_src
    r  = Δy * cos(θ1)
    τ  = t - Δy * sin(θ1) / c1 + r^2 / (2 * z_focus_λ * λ0 * c1)
    τ <= 0 && return 0.0
    env = τ < n_ramp * T0 ? 0.5 * (1 - cos(π * τ / (n_ramp * T0))) : 1.0
    return A * env * sin(ω * τ)
end


# ============================================================
# 3. 描画
# ============================================================
function make_frame(g, u, t; clim)
    sk = plot_skip
    xv = g.xs[1:sk:end] ./ λ0
    yv = g.ys[1:sk:end] ./ λ0
    uv = @view u[1:sk:end, 1:sk:end]

    ttl = @sprintf("t = %5.1f T0   |   λ0=%.2f m, n1=%.2f -> n2=%.2f, θ1=%.1f°, W=%.1fλ0",
                   t / T0, λ0, n1, n2, θ1_deg, W_beam)

    plt = heatmap(xv, yv, uv;
                  c = cgrad(:RdBu, rev = true),
                  clims = (-clim, clim),
                  aspect_ratio = :equal,
                  xlabel = "x / λ0", ylabel = "y / λ0",
                  title = ttl, titlefontsize = 9,
                  colorbar_title = "u",
                  size = (760, 1050),
                  xlims = (first(xv), last(xv)),
                  ylims = (first(yv), last(yv)))

    # 境界線
    vline!(plt, [g.x_int / λ0], lc = :black, lw = 1.5, label = "")

    # Snell の法則による理論的な光線（細い破線）— 数値解との比較用
    y_hit = (g.y_src + g.x_int * tan(θ1)) / λ0
    xi    = g.x_int / λ0
    x_end = last(xv)
    plot!(plt, [0.0, xi], [g.y_src / λ0, y_hit],
          lc = :gray30, ls = :dash, lw = 1.0, label = "")            # 入射
    plot!(plt, [xi, 0.0], [y_hit, y_hit + xi * tan(θ1)],
          lc = :gray30, ls = :dot, lw = 1.0, label = "")             # 反射
    if has_transmission
        plot!(plt, [xi, x_end], [y_hit, y_hit + (x_end - xi) * tan(θ2)],
              lc = :gray30, ls = :dash, lw = 1.0, label = "")        # 屈折
    end

    annotate!(plt, 0.3, last(yv) - 0.6,
              text(@sprintf("medium 1: n1=%.2f", n1), 8, :black, :left))
    annotate!(plt, xi + 0.3, last(yv) - 0.6,
              text(@sprintf("medium 2: n2=%.2f", n2), 8, :black, :left))
    return plt
end


# ============================================================
# 4. 時間発展（FDTD 本体）
# ============================================================
function run()
    g = build_grid()
    Nx, Ny, dx = g.Nx, g.Ny, g.dx

    dt      = CFL * dx / max(c1, c2)
    nsteps  = ceil(Int, T_end_T0 * T0 / dt)
    save_every = max(1, nsteps ÷ n_frames)
    n_snap     = clamp(round(Int, t_snap_T0 * T0 / dt), 1, nsteps)

    # 周波数領域モニタ：末尾 n_dft_T0 周期にわたって走査 DFT を積算する
    n_dft_start = max(1, nsteps - round(Int, n_dft_T0 * T0 / dt))

    println("="^64)
    println(" 有限幅ビームの斜め入射（2次元スカラー波 FDTD）")
    println("="^64)
    @printf("  基準波長 λ₀ = %.3f m,  基準波速 c₀ = %.3f m/s,  周期 T₀ = %.3f s\n",
            λ0, c0, T0)
    @printf("  媒質1  n₁ = %.3f  → c₁ = %.4f,  λ₁ = %.4f m\n", n1, c1, λ0 / n1)
    @printf("  媒質2  n₂ = %.3f  → c₂ = %.4f,  λ₂ = %.4f m\n", n2, c2, λ0 / n2)
    @printf("  入射角 θ₁ = %.2f deg,  ビーム幅 W = %.2f λ₀ (強度 1/e² 全幅)\n",
            θ1_deg, W_beam)
    @printf("  波源: ガウシアン開口 w₀ = %.3f λ₀, y方向開口長 = %.3f λ₀, %s\n",
            g.w0 / λ0, g.aper / λ0,
            isfinite(z_focus_λ) ?
                @sprintf("ウエスト距離 z_f = %.2f λ₀", z_focus_λ) : "コリメート")
    @printf("  レイリー長 W²/λ₁ ≈ %.1f λ₀（この距離を超えると発散が効く）\n",
            W_beam^2 * n1)
    if has_transmission
        @printf("  Snell の理論屈折角 θ₂ = %.3f deg\n", rad2deg(θ2))
    else
        @printf("  Snell: 全反射（sinθ₂ = %.3f > 1, 臨界角 %.2f deg）\n",
                sinθ2, rad2deg(asin(n2 / n1)))
    end
    println("-"^64)
    @printf("  格子 %d × %d,  dx = %.5f m (最短波長あたり %d 点)\n",
            Nx, Ny, dx, ppw)
    @printf("  dt = %.5f s,  ステップ数 = %d,  クーラン数 = %.3f\n",
            dt, nsteps, CFL)
    @printf("  GIF フレーム数 = %d\n", nsteps ÷ save_every)
    println("="^64)

    # 場（[j,i] = [y, x]）
    up = zeros(Float64, Ny, Nx)   # u^{n-1}
    u  = zeros(Float64, Ny, Nx)   # u^{n}
    un = zeros(Float64, Ny, Nx)   # u^{n+1}

    # 周波数領域モニタ（Lumerical の frequency-domain profile monitor 相当）。
    # 実場 u = Re[U e^{-iωt}] に対し、定常状態で
    #     U ≈ (2/N) Σₙ uₙ e^{+iω tₙ}
    # を積算すれば、単一周波数の複素振幅 U が直接得られる。
    # 時間平均 <u²> と違い、過渡成分や他の周波数成分が混じらない。
    Udft = zeros(ComplexF64, Ny, Nx)

    # 係数 (c dt/dx)²
    cc = similar(u)
    @inbounds for k in eachindex(cc)
        cc[k] = (g.c[k] * dt / dx)^2
    end
    # Mur 吸収境界の係数 (c dt - dx)/(c dt + dx)
    mur = similar(u)
    @inbounds for k in eachindex(mur)
        mur[k] = (g.c[k] * dt - dx) / (g.c[k] * dt + dx)
    end

    # 反射ビーム（振幅は |r| 倍で弱い）も見えるよう、少し飽和気味にする
    clim = 0.5 * A
    anim = Animation()
    n_dft = 0

    t_start = time()
    for n in 1:nsteps
        t = n * dt

        # --- 内部の更新 ---
        @inbounds for i in 2:(Nx - 1)
            for j in 2:(Ny - 1)
                lap = u[j, i + 1] + u[j, i - 1] + u[j + 1, i] + u[j - 1, i] -
                      4.0 * u[j, i]
                un[j, i] = 2.0 * u[j, i] - up[j, i] + cc[j, i] * lap
            end
        end

        # --- 1次 Mur 吸収境界 ---
        @inbounds for j in 2:(Ny - 1)
            un[j, 1]  = u[j, 2]      + mur[j, 1]  * (un[j, 2]      - u[j, 1])
            un[j, Nx] = u[j, Nx - 1] + mur[j, Nx] * (un[j, Nx - 1] - u[j, Nx])
        end
        @inbounds for i in 1:Nx
            un[1, i]  = u[2, i]      + mur[1, i]  * (un[2, i]      - u[1, i])
            un[Ny, i] = u[Ny - 1, i] + mur[Ny, i] * (un[Ny - 1, i] - u[Ny, i])
        end

        # --- 波源（左端の開口だけを駆動。窓の外は吸収境界のまま）---
        @inbounds for j in 1:Ny
            w = g.wsrc[j]
            w == 0.0 && continue
            un[j, 1] = w * drive(g.ys[j], t, g.y_src) + (1.0 - w) * un[j, 1]
        end

        # --- スポンジ層 ---
        @inbounds for k in eachindex(un)
            un[k] *= g.damp[k]
            u[k]  *= g.damp[k]
        end

        # --- 配列の入れ替え ---
        up, u, un = u, un, up

        # --- 周波数領域モニタ（走査 DFT）---
        if n >= n_dft_start
            e = cis(ω * t)                      # exp(+iωt)
            @inbounds for k in eachindex(Udft)
                Udft[k] += u[k] * e
            end
            n_dft += 1
        end

        # --- フレーム保存 ---
        if n % save_every == 0
            frame(anim, make_frame(g, u, t; clim = clim))
        end

        # --- 途中スナップショット（波頭が伝播している最中の 1 枚）---
        if n == n_snap
            p = joinpath(OUTDIR, "refraction_beam_front.png")
            savefig(make_frame(g, u, t; clim = clim), p)
            println("  途中スナップショットを保存: ", p)
        end
    end
    @printf("  計算時間: %.1f s\n", time() - t_start)

    Udft .*= 2 / max(n_dft, 1)
    @printf("  周波数領域モニタ: %d ステップ (= %.2f 周期) を積算\n",
            n_dft, n_dft * dt / T0)

    # --- GIF（瞬時場。波頭の伝播が見える）---
    gif_path = joinpath(OUTDIR, "refraction_beam.gif")
    gif(anim, gif_path, fps = 20)
    println("  アニメを保存: ", gif_path)

    # --- 最終スナップショット（瞬時場）---
    snap_path = joinpath(OUTDIR, "refraction_beam_snapshot.png")
    savefig(make_frame(g, u, nsteps * dt; clim = clim), snap_path)
    println("  静止画を保存: ", snap_path)

    # --- 周波数領域マップ（Lumerical の profile monitor と同じ見せ方）---
    #   |U|  : 振幅。Lumerical の "E field" 表示に相当
    #   |U|² : 強度。振幅は強度の平方根なので、強度 1% の裾が振幅では 10%
    #          として見えてしまう。ビームの太さを議論するときは強度で見ること。
    sk = plot_skip
    for (field, tag, ttl) in (
            (abs.(Udft),  "amplitude", "frequency-domain amplitude |U|  (normalized)"),
            (abs2.(Udft), "intensity", "frequency-domain intensity |U|^2  (normalized)"))
        fmax = maximum(field)
        plt = heatmap(g.xs[1:sk:end] ./ λ0, g.ys[1:sk:end] ./ λ0,
                      (@view field[1:sk:end, 1:sk:end]) ./ fmax;
                      c = :inferno, clims = (0, 1),
                      aspect_ratio = :equal,
                      xlabel = "x / λ0", ylabel = "y / λ0",
                      title = ttl, titlefontsize = 10, size = (760, 1050),
                      xlims = (0.0, Lx_λ), ylims = (-Ly_λ / 2, Ly_λ / 2))
        vline!(plt, [g.x_int / λ0], lc = :white, lw = 1.5, label = "")
        p = joinpath(OUTDIR, "refraction_beam_$(tag).png")
        savefig(plt, p)
        println("  $(tag) マップを保存: ", p)
    end

    # --- 検証 ---
    verify_ky(g, Udft)
    if has_transmission
        verify_angle(g, abs2.(Udft))
    end

    return nothing
end


"""
    verify_ky(g, U)

位相勾配から、境界に平行な波数成分 ky を直接測る。

  ・ky は界面で保存される（= これが Snell の法則の中身そのもの）
  ・媒質1 では入射波と反射波が重なるが、両者の ky は等しいので
    測定値は汚れない
  ・強度重心法と違い、ビームの裾の非対称性や弱い混入に影響されにくい

各列で ky = arg(U[j+1] · conj(U[j])) / dy を |U|² で重み付き平均する。
"""
function verify_ky(g, U)
    k1 = 2π * n1 / λ0
    k2 = 2π * n2 / λ0
    dy = g.ys[2] - g.ys[1]

    ky_at(i) = begin
        num = 0.0; den = 0.0
        @inbounds for j in 1:(g.Ny - 1)
            w = abs2(U[j, i])
            den += w
            num += w * angle(U[j + 1, i] * conj(U[j, i]))
        end
        den <= 0 ? NaN : num / den / dy
    end

    i1 = argmin(abs.(g.xs .- (g.x_int - 2.0 * λ0)))   # 媒質1 側
    i2 = argmin(abs.(g.xs .- (g.x_int + 3.0 * λ0)))   # 媒質2 側
    ky1 = ky_at(i1)
    ky2 = ky_at(i2)
    ky_th = k1 * sin(θ1)

    println("-"^64)
    println("  【検証】位相勾配から測った ky（界面で保存される量）")
    @printf("    理論     ky = k₁sinθ₁ = %.5f\n", ky_th)
    @printf("    媒質1 (x=%.2f λ₀) ky = %.5f   (誤差 %+.3f %%)\n",
            g.xs[i1] / λ0, ky1, 100 * (ky1 - ky_th) / ky_th)
    @printf("    媒質2 (x=%.2f λ₀) ky = %.5f   (誤差 %+.3f %%)\n",
            g.xs[i2] / λ0, ky2, 100 * (ky2 - ky_th) / ky_th)
    if has_transmission
        @printf("    ky₂ から逆算した θ₂ = %.3f deg  /  理論 %.3f deg  (差 %+.3f deg)\n",
                rad2deg(asin(clamp(ky2 / k2, -1, 1))), rad2deg(θ2),
                rad2deg(asin(clamp(ky2 / k2, -1, 1)) - θ2))
    end
end


"""
    verify_angle(g, I)

媒質2 の 2 つの断面で強度重心（ビーム中心）を求め、
その傾きから屈折角を実測して Snell の理論値と比べる。
"""
function verify_angle(g, I)
    xa = g.x_int + probe_a_λ * λ0
    xb = g.x_int + probe_b_λ * λ0
    ia = argmin(abs.(g.xs .- xa))
    ib = argmin(abs.(g.xs .- xb))

    # プローブが吸収層に入っていないか確認する（入ると測定値が壊れる）
    x_sponge = last(g.xs) - sponge_λ * λ0
    if xb >= x_sponge
        @printf("  [警告] プローブ x = %.2f λ₀ が吸収層 (x ≥ %.2f λ₀) に入っています。\n",
                xb / λ0, x_sponge / λ0)
        println("         probe_b_λ を小さくするか Lx_λ を大きくしてください。")
    end

    # 主ローブだけを使った強度重心（弱い回折裾や背景に引きずられないよう
    # 列内最大値の 25% 以上のセルに限定する）
    centroid(i) = begin
        col = collect(@view I[:, i])
        thr = 0.25 * maximum(col)
        w   = [c >= thr ? c : 0.0 for c in col]
        s   = sum(w)
        s <= 0 ? NaN : sum(w .* g.ys) / s
    end

    # ビーム幅（強度の 2 次モーメント）。重心の周り ±6λ0 に限って、
    # 閾値を掛けずに素直な 2σ を求め、伝播方向に垂直な幅へ射影する。
    width(i, ȳ) = begin
        col = @view I[:, i]
        s = 0.0; s2 = 0.0
        for j in eachindex(col)
            abs(g.ys[j] - ȳ) > 6.0 * λ0 && continue
            s  += col[j]
            s2 += col[j] * (g.ys[j] - ȳ)^2
        end
        s <= 0 ? NaN : 2 * sqrt(s2 / s) * cos(θ2)
    end

    ya = centroid(ia)
    yb = centroid(ib)
    θ2_meas = atan((yb - ya) / (g.xs[ib] - g.xs[ia]))
    wa = width(ia, ya)
    wb = width(ib, yb)
    # 2 断面の幅からビームの発散半角を実測する
    z_ab  = (g.xs[ib] - g.xs[ia]) / cos(θ2)
    div_meas = atan((wb - wa) / 2 / z_ab)

    println("-"^64)
    println("  【検証】媒質2 でのビーム中心の傾きから屈折角を実測")
    @printf("    x = %.2f λ₀ でのビーム中心 y = %+.3f λ₀\n",
            g.xs[ia] / λ0, ya / λ0)
    @printf("    x = %.2f λ₀ でのビーム中心 y = %+.3f λ₀\n",
            g.xs[ib] / λ0, yb / λ0)
    @printf("    実測 θ₂ = %.3f deg   /   理論 θ₂ = %.3f deg   (差 %.3f deg)\n",
            rad2deg(θ2_meas), rad2deg(θ2), rad2deg(θ2_meas - θ2))
    println("-"^64)
    println("  【検証】媒質2 でのビーム幅（強度の 2σ、伝播方向に垂直）")
    @printf("    x = %.2f λ₀ : 2σ = %.3f λ₀\n", g.xs[ia] / λ0, wa / λ0)
    @printf("    x = %.2f λ₀ : 2σ = %.3f λ₀\n", g.xs[ib] / λ0, wb / λ0)
    @printf("    実測の発散半角 = %.2f deg\n", rad2deg(div_meas))
    # ガウシアンビームの遠方発散半角 θ_div = λ/(π w0)（媒質2 では λ2 = λ0/n2）
    @printf("    理論の目安 λ₂/(π w₀) = %.2f deg （w₀ = %.2f λ₀）\n",
            rad2deg(atan((λ0 / n2) / (π * W_beam * λ0 / 2))), W_beam / 2)
    println("-"^64)
end


run()
