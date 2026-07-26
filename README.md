# 波の屈折と負の屈折率メタマテリアル

2次元の波動方程式と Maxwell 方程式を Julia で数値的に解き、
**屈折** と **負の屈折率** を可視化するコード一式です。

📘 **[指導書（HTML）を読む](https://NK-1994.github.io/wave-refraction/guide/)**
— Julia の環境構築から負の屈折率の再現まで、順を追って説明しています。
数値計算の経験がなくても読めるように書いてあります。

<!-- GitHub Pages を有効にした場合は、上のリンクを
     https://<ユーザー名>.github.io/<リポジトリ名>/guide/ に差し替えてください -->

---

## できること

| | |
|---|---|
| 平面波の斜め入射 | Helmholtz 方程式の厳密解。Snell の法則と Fresnel 係数を境界条件から導出 |
| 有限幅ビームの屈折 | 2次元スカラー波の FDTD。波源から波頭が伝播する様子 |
| 全反射 | 臨界角を超えた入射。エバネッセント波 |
| **負の屈折率** | 2次元 TM Maxwell + Lorentz/Drude 分散（ADE 法）。ビーム軌跡が Z 字になる |

## 必要なもの

- Julia 1.9 以降
- Plots.jl

```bash
brew install julia
julia -e 'using Pkg; Pkg.add("Plots")'
```

詳しい手順は[指導書の第1章](guide/index.html)にあります。

## 実行

```bash
# 平面波の斜め入射（解析解）
julia refraction_plane_wave.jl

# 有限幅ビームの屈折（スカラー波 FDTD）
julia refraction_beam_fdtd.jl

# 負の屈折率スラブ（Maxwell + 分散）
julia negative_index_fdtd.jl

# 入射角・波長を変えた GIF をまとめて生成
zsh make_gifs.sh
```

いずれもファイル冒頭の `const` を書き換えるだけでパラメータを変更できます。

## ファイル

| ファイル | 内容 |
|---|---|
| `refraction_plane_wave.jl` | Helmholtz 方程式の厳密解（時間発展なし） |
| `refraction_beam_fdtd.jl` | スカラー波 FDTD。有限幅ガウシアンビーム、周波数領域モニタ |
| `negative_index_fdtd.jl` | 2次元 TM Maxwell + Lorentz/Drude 分散。負の屈折率 |
| `beam_spread_test.jl` | ビームの発散が射出角度に依存しないことの検証 |
| `make_gifs.sh` | 入射角・波長を変えた GIF の一括生成 |
| `negative_zoom/zoom.jl` | 界面付近を拡大した GIF の生成 |
| `guide/` | 指導書（HTML） |

## 主な結果

`negative_index_fdtd.jl` は実行のたびに検証結果を出力します。

```
【検証1】ky（界面で保存される量）
  理論 k₀sinθ₁ = +4.44288
  スラブ手前   = +4.44159  (誤差 -0.03 %)
  スラブ内部   = +4.39363  (誤差 -1.11 %)
  スラブ後     = +4.33543  (誤差 -2.42 %)

【検証2】kx（負屈折ならスラブ内で符号が反転する）
  スラブ手前 = +4.29485
  スラブ内部 = -4.49069   ← 負！ 位相が -x 方向に進む = 負の屈折
  スラブ後   = +4.52741
```

境界に平行な波数 `ky` が保存され、伝播方向の波数 `kx` だけが符号を変える
——これが負の屈折の完全な記述です。

## 注意

大きい GIF（各 10〜30 MB）はリポジトリに含めていません。
上のスクリプトを実行すれば生成されます。
指導書が参照している軽量版は `guide/img/` にあります。

## ライセンス

MIT License — Copyright (c) 2026 Keisuke Nakashi, Kaichi Tokorozawa Secondary School

コード・指導書とも自由に利用、改変、再配布できます。
著作権表示とライセンス条文を残してください。無保証です。
詳細は [LICENSE](LICENSE) を参照してください。

## 物理モデルについて

すべて2次元スカラー波、または2次元 TM Maxwell 方程式です。
スカラー波は音波・SH 弾性波・TE 電磁波・線形長波（津波）に共通する形なので、
津波に読み替える場合は `n = √(H₀/H)`（H は水深）となり、
**水深の配置がそのまま屈折率の設計になります**。
