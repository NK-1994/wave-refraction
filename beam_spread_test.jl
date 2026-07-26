# 検証: ビームを「傾けて射出する」ことが回折の広がりを増やすか？
#   境界なし（一様媒質）で、垂直幅 W が同じビームを θ=0° と θ=35° で射出し、
#   ビーム軸に沿った同じ距離 z における「垂直方向のビーム幅」を比較する。
#   もし一致すれば、傾けること自体は広がりに無関係 → 境界を傾けても改善しない。

using Printf

const λ0 = 1.0
const c0 = 1.0
const A  = 1.0
const W  = 5.0          # 垂直幅 [λ0]
const T0 = λ0 / c0
const ω  = 2π / T0
const ppw = 16
const CFL = 0.5
const n_ramp = 2.0
const T_end_T0 = 22.0

function run_case(θ_deg, y_src_λ, Ly_λ, Lx_λ, z_probe_λ)
    θ = deg2rad(θ_deg)
    dx = λ0 / ppw
    Nx = round(Int, Lx_λ * λ0 / dx) + 1
    Ny = round(Int, Ly_λ * λ0 / dx) + 1
    xs = range(0.0, Lx_λ * λ0, length = Nx)
    ys = range(-Ly_λ * λ0 / 2, Ly_λ * λ0 / 2, length = Ny)
    dt = CFL * dx / c0

    y_src = y_src_λ * λ0
    aper  = W * λ0 / cos(θ)
    wsrc  = zeros(Ny)
    for j in 1:Ny
        s = (ys[j] - y_src) / (aper / 2)
        wsrc[j] = abs(s) <= 1 ? cos(π * s / 2)^2 : 0.0
    end

    sponge = 16
    damp = ones(Ny, Nx)
    for i in 1:Nx, j in 1:Ny
        d = min(Nx - i, j - 1, Ny - j)
        d < sponge && (damp[j, i] = 1 - 0.04 * ((sponge - d) / sponge)^2)
    end

    cc  = (c0 * dt / dx)^2
    mur = (c0 * dt - dx) / (c0 * dt + dx)

    up = zeros(Ny, Nx); u = zeros(Ny, Nx); un = zeros(Ny, Nx); I = zeros(Ny, Nx)
    nsteps = ceil(Int, T_end_T0 * T0 / dt)
    n_avg_start = nsteps - round(Int, 4 * T0 / dt)
    n_avg = 0

    for n in 1:nsteps
        t = n * dt
        @inbounds for i in 2:(Nx-1), j in 2:(Ny-1)
            lap = u[j,i+1] + u[j,i-1] + u[j+1,i] + u[j-1,i] - 4u[j,i]
            un[j,i] = 2u[j,i] - up[j,i] + cc * lap
        end
        @inbounds for j in 2:(Ny-1)
            un[j,1]  = u[j,2]    + mur * (un[j,2]    - u[j,1])
            un[j,Nx] = u[j,Nx-1] + mur * (un[j,Nx-1] - u[j,Nx])
        end
        @inbounds for i in 1:Nx
            un[1,i]  = u[2,i]    + mur * (un[2,i]    - u[1,i])
            un[Ny,i] = u[Ny-1,i] + mur * (un[Ny-1,i] - u[Ny,i])
        end
        @inbounds for j in 1:Ny
            w = wsrc[j]; w == 0 && continue
            τ = t - (ys[j] - y_src) * sin(θ) / c0
            d = 0.0
            if τ > 0
                env = τ < n_ramp * T0 ? 0.5 * (1 - cos(π * τ / (n_ramp * T0))) : 1.0
                d = A * env * sin(ω * τ)
            end
            un[j,1] = w * d + (1 - w) * un[j,1]
        end
        @inbounds for k in eachindex(un)
            un[k] *= damp[k]; u[k] *= damp[k]
        end
        up, u, un = u, un, up
        if n >= n_avg_start
            @inbounds for k in eachindex(I); I[k] += u[k]^2; end
            n_avg += 1
        end
    end
    I ./= n_avg

    # ビーム軸に沿った距離 z の位置 → x = z cosθ
    results = Float64[]
    for z in z_probe_λ
        x = z * cos(θ) * λ0
        i = argmin(abs.(xs .- x))
        col = I[:, i]
        # 主ローブに限定（最大値の 5% 以上）して 2 次モーメントから幅を出す
        thr = 0.05 * maximum(col)
        w = [c >= thr ? c : 0.0 for c in col]
        s = sum(w)
        ȳ = sum(w .* ys) / s
        σ = sqrt(sum(w .* (ys .- ȳ).^2) / s)
        # y 方向の幅 → 伝播方向に垂直な幅へ射影
        push!(results, 2σ * cos(θ) / λ0)
    end
    return results
end

z_probe = [3.0, 7.0, 11.0]

println("="^70)
println(" ビーム幅（伝播方向に垂直、2σ 換算）[λ0]   ── 垂直幅 W = $(W) λ0 で共通")
println("="^70)
@printf("  %-14s", "z [λ0] =")
for z in z_probe; @printf("%9.1f", z); end
println()

r0  = run_case(0.0,   0.0, 24.0, 13.0, z_probe)
r35 = run_case(35.0, -8.0, 26.0, 13.0, z_probe)

@printf("  %-14s", "θ = 0°  ")
for v in r0;  @printf("%9.3f", v); end
println()
@printf("  %-14s", "θ = 35° ")
for v in r35; @printf("%9.3f", v); end
println()
@printf("  %-14s", "差 [%]  ")
for k in eachindex(r0); @printf("%9.2f", 100 * (r35[k] - r0[k]) / r0[k]); end
println()
println("="^70)
