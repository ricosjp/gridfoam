# gridfoam 設計・実装レビューと改善計画

2026-12-16 時点の `imprve/body_force`（`4ade6c11`）を対象とする。優先度は、誤った計算結果を正常と判断するリスク、影響範囲、再現性を基準にした。工数と完了条件の数値は提案値である。

**実施状況（2026-12-17）**　項目 0 は `641b1470` で対応済み。項目 1 は `develop`（`fee19408`）から作成した `fix/immersed-pressure-flux` で実装し、下記の 12 条件すべてで局所保存を確認した。以下の課題と再現値はレビュー時点の記録である。

**レビューで最優先とした課題は、埋め込み境界で圧力を固定したセルの流量収支である。** 8 セルのケースで、圧力の線形残差が約 `7.2e-16` まで下がっても、1 セルの `|div(phi)|` が `3.02` 残った。SIMPLE・PISO・PIMPLE に共通するため、局所保存の回帰テストを復元した。

設計面では、格子が分断されたときの圧力基準、反復途中で参照する場の更新時点、再メッシュが完了したとみなす時点の 3 点を明確にする。いずれも複数の処理が共有する前提であり、個々のソルバーが正常終了しても結果全体の整合性は保証されない。

## 進め方

| 順番 | 優先度 | 変更単位 | 目安 | 完了の判断 |
|---|---|---|---|---|
| 0 | P0 | CPU テストを CUDA 設定から分離 | 0.5〜1 人日 | CUDA なしで熱連成の 3 件と既定テストが通る |
| 1 | P0 | 埋め込み境界の圧力補正で流量収支を復元 | 2〜4 人日 | 末尾の 12 条件で全セルの `max(abs(div(phi))) < 1e-8` |
| 2 | P0 | 分断された領域ごとに圧力基準と流量収支を処理 | 3〜5 人日 | 2 領域の再現例で各領域の圧力が一意になり、流入出の不整合を検知できる |
| 3 | P1 | 未収束の線形解に対する暗黙微分を保護 | 1〜2 人日 | 未収束時に勾配を誤って返さず、収束時は密行列解の勾配と一致する |
| 4 | P1 | PIMPLE のユーザー方程式が読む乱流場を統一 | 1〜2 人日 | 各ステージで定義した時点の `nut` と `k` を読み、スカラー解も一致する |
| 5 | P1 | YAML の誤記と非有限値を検出 | 2〜3 人日 | 既存 49 ケースの移行を確認し、誤記や無限大の許容誤差を読み込み時に検出する |
| 6 | P1 | 再メッシュの失敗時に格子と場の不整合を防止 | 2〜4 人日 | 失敗後に旧格子で続行できるか、再初期化まで実行を禁止できる |
| 7 | P2 | 方程式の組み立てと拡張モジュールの契約を整理 | 2〜4 人日 | 境界の二重評価が消え、拡張の実行可否と重みの適用先を検証できる |
| 8 | P2 | CI の文書ビルド整理・数値検証の自動化・性能測定 | 1〜3 人日 | MR と公開時の文書ビルドを各 1 回にし、小規模な数値検証を継続実行する。CPU と CUDA の計測を区別して記録する |

**P0 は次のリリース前に 5.5〜10 人日、P1 はその後 6〜11 人日、P2 は 3〜7 人日を見込む。** 既存のテスト環境を使い、各項目の実装と回帰テストを含めた概算である。GPU 環境の調達や性能最適化の工数は含めていない。

0 の後、1 と 2 は別々の回帰テストと修正に分け、同じ圧力補正経路で結合試験を行う。3〜6 はそれぞれ独立して進められる。7 の共通化は 1〜4 で期待値を固定してから着手する。8 の計測は先に始めてよい。

## 維持する設計

- [依存レイヤー](../pyproject.toml)と[構造テスト](../tests/unit/test_architecture.py)は維持する。現時点の import-linter は 198 ファイル、1,177 依存を解析し、契約違反は 0 件だった。
- [CouplingIteration](../src/gridfoam/algorithm/coupling/iteration.py) による反復順序の共有と、[IBodyForce・ICoupledStage](../src/gridfoam/algorithm/coupling/interfaces.py) による物理モデルの分離を活かす。直近の熱連成・乱流輸送の共通化を土台に、計算途中でどの場を読み、どの条件を保証するかを明確にする。
- [WeightedEquation](../src/gridfoam/equation/weighted.py) の重み付け・緩和・拘束・求解の順序を保つ。圧力補正では物理流束を再構成するための元の行列と、拘束を適用した求解専用の行列を区別し続ける。

## 0. CPU で熱連成テストを実行できるようにする

レビュー時の `TestHeatAssembly` は [simple_boussinesq.yaml](../assets/heat/simple_boussinesq.yaml#L143) の `device: cuda` を引き継ぎ、CPU 環境では格子生成時点で失敗していた。

**確認結果**　[load_asset](../tests/helpers/cases.py#L42) でテスト用の設定に CPU を明示し、サンプル本体のデバイス指定を維持した。[TestNumerics](../tests/integration/runner/test_initialize.py#L197) に移った放射あり・なしと複数の体積力の 3 件は CUDA なしで成功した。

## 1. 圧力固定セルでも局所保存を満たす

**修正前の再現結果**　8×1×1 の流路を平面で切り、埋め込み面を圧力固定・速度ゼロ勾配にした。表は 1 ステップ後の全セルでの `max(abs(div(phi)))`。θ は [immersed_plane_grid](../tests/helpers/grids.py#L113) に渡すセル幅に対する境界位置で、すべての線形求解が収束した。

| θ | 圧力固定セル（0 始まり） | SIMPLE | PISO | PIMPLE |
|---|---|---:|---:|---:|
| 0.30 | なし | 1.39e-15 | 1.39e-15 | 1.39e-15 |
| 0.05 | 3 | 3.0165 | 3.1977 | 1.7141 |
| 0.03 | 3 | 3.0165 | 3.1977 | 1.7141 |
| 0.00 | 3 | 1.39e-15 | 1.39e-15 | 1.39e-15 |

[境界の線形化](../src/gridfoam/boundary/correct.py#L277)は近接した完全 Dirichlet 面の勾配係数をゼロにし、[固定値の消去](../src/gridfoam/fv/matrix.py#L505)は対象セルの保存式を値の拘束に置き換える。修正前の[圧力補正処理](../src/gridfoam/algorithm/coupling/corrector.py#L422)では、[設計資料](source/contributor_guide/architecture/data_contracts.rst#L223)にある保存式からの境界流束の復元が抜けていた。旧実装は `449f0722` の `_close_fixed_cell_flux` と `test_immersed_pressure_projection_conserves_every_cell` にあり、後に `f0021c83` と `b3343bab` でそれぞれ削除されている。

1. 末尾の再現例を [圧力補正の結合テスト](../tests/integration/algorithm/coupling/test_corrector.py)に追加する。固定値、セルごとの収支、通常の内面流束を個別に検査する。
2. 境界評価時に、拘束対象の面と隣接セルの対応を保持する。最後の非直交補正で得た流束から、各固定セルの不均衡 `V * div(phi)` を求め、対象面に面積比で配分して差し引く。通常面・Neumann 面・部分混合面は変更しない。
3. [汎用 Poisson 解法](../src/gridfoam/algorithm/support/poisson.py)も、保存が必要な流束補正で同じ処理を使えるようにする。複数面が同じセルを拘束する場合、面の両側、境界値に対する勾配、時間履歴の維持も試験する。

この補正が保証するのはセル全体の流量収支である。各面の法線微分の精度は別に評価する。

**修正後の確認結果**　[圧力補正の回帰テスト](../tests/integration/algorithm/coupling/test_corrector.py#L109)は修正前に 12 条件中 6 条件で失敗した。[境界面ごとの流量補正](../src/gridfoam/algorithm/support/poisson.py#L64)を適用した後、付録の手順で全 12 条件の最大絶対発散は `1.39e-15` になった。[Poisson 求解のテスト](../tests/unit/algorithm/support/test_poisson.py#L101)では面積比 2 対 1 の分配、部分混合面・Neumann 面の流束の維持、非ゼロの右辺、固定値に対する勾配、時間履歴を確認した。

既定の CPU テストは実行時型検査を切り、`COVERAGE_CORE=sysmon` で 2,438 件成功、行カバレッジ 96.67%。圧力補正、Poisson 求解、境界、随伴状態、ポテンシャル流れ、初期化の 115 件は実行時型検査を有効にして成功した。

## 2. 圧力の基準を連結領域ごとに決める

**行列で確認済み。** 上の 8 セルを θ=0.30 の平面で 2 領域に分け、圧力の直交 Laplacian を密行列にして階数を調べた。全境界をゼロ勾配にすると階数は 6。セル 0 に基準圧を設定しても 7/8 にとどまる。右端だけ固定圧とした場合も 7/8 だった。残った領域では圧力に任意の定数を足せる。これだけで全ケースの速度や流量が誤るとは限らない。

[needs_reference・reference_cell・adjust_phi](../src/gridfoam/algorithm/support/phi.py#L30) は全格子で固定値の有無と流量を判定し、[with_reference](../src/gridfoam/fv/matrix.py#L567) は 1 セルを処理する。分断された領域では、別領域の固定圧や流量が判定に影響する。

- 通常の内面の接続から連結成分を求め、格子に紐付けて保持する。各成分に実際に効く固定圧・固定セルがあるか判定し、基準が足りない成分には基準セルまたは平均圧の拘束を与える。既存の `pRefCell` と `pRefValue` の指定を尊重し、追加の基準はログに記録する。
- 流入出の整合性も成分ごとに検査する。調整可能な流出口がない不整合は成分を示して停止する。参照圧の追加で不整合を隠さない。
- 判定には [dense_ldu](../tests/helpers/matrices.py) と `torch.linalg.matrix_rank` を使い、上の両条件で拘束後の階数 8 を確認する。単一領域では従来の解を保ち、再メッシュ時には成分を再計算する。

## 3. 未収束の線形解に対する暗黙微分を保護する

**低水準の solve で再現済み。** `A = diag(a, 2)`、`a = 1`、`b = (1, 1)`、目的関数を解の第 1 成分とした。初期値ゼロ、前処理なし、許容誤差 `1e-12`、`relTol=0` の PCG で比較した。

| 計算 | 順方向の収束 | 解の第 1 成分 | a に対する微分 |
|---|---|---:|---:|
| 1 反復で打ち切り、暗黙微分 | 未収束 | 2/3 | −2/3 |
| 1 反復で打ち切り、反復を自動微分 | 未収束 | 2/3 | −2/9 |
| 2 反復で収束、暗黙微分 | 収束 | 1 | −1 |

[solve_components](../src/gridfoam/linalg/_components.py#L78) は順方向の収束を確認せずに随伴計算を登録する。[逆方向](../src/gridfoam/linalg/adjoint.py#L124)では転置系の収束を検査するが、この例では転置系だけが 1 反復で収束する。返された −2/3 は、求めたい厳密解の微分とも、実際に実行した 1 反復の微分とも異なる。[FlowProblem](../src/gridfoam/runner/flow_problem.py#L524) と [SimpleProblem](../src/gridfoam/adjoint/simple.py) には既に順方向の未収束チェックがある。

- 暗黙微分を登録する直前に、各成分の未収束・特異性・非有限残差を検査する。エラーにはソルバー名、成分、反復数、残差を含め、上位層で場名とステップを付ける。
- 勾配を要求しない通常計算の警告動作は維持する。有限回の反復を微分したい利用者には、対応する Krylov 法で `unrolled` を明示する方法と、初期推定値・前処理の微分範囲を案内する。
- [線形ソルバーのテスト](../tests/unit/linalg/test_solve.py) に上の例とベクトルの一部だけ未収束になる例を追加する。収束時には密行列と比較し、転置系のみが未収束となる既存テストも残す。

## 4. ユーザー方程式が参照する乱流場の時点を揃える

**差を再現済み。** [既存の k–ε チャネル](../tests/integration/runner/test_user_equations.py#L62)の `_case(..., transient=True)` で外側反復を 2 回、`turbOnFinalIterOnly=false` とした。初回ステップの `afterPressure` で、辞書内の `nut` と乱流モデル内の `nut` の最大絶対差は `8.21e-3`。同じ時点でモデルの値を反映してスカラー `b` を解き直すと、解の最大絶対差は `3.12e-4` になった。`true` では両方の差がゼロだった。

[CouplingIteration](../src/gridfoam/algorithm/coupling/iteration.py#L163) は乱流の更新結果を `turbulence_state` に保持する。[圧力補正後の処理](../src/gridfoam/runner/simulation.py#L90) は [with_coupling](../src/gridfoam/runner/state.py#L146) だけで場を参照し、[with_models](../src/gridfoam/runner/state.py#L176) が呼ばれるのは流れの計算がすべて終わった後になる。

推奨する仕様は、`beforeMomentum` がステップ冒頭、`afterPressure` がその時点で完了した最新のモデル更新、`afterTurbulence` が最終更新後の値を読むこと。特に `afterPressure` では、最終反復の乱流更新を先取りしない。まず参照直前にモデルの値を反映し、その後は `TurbulenceState` を更新元として、ユーザー方程式と出力が共通の方法で場を取得する。外側反復 1・2 回と最終反復限定の有無を組み合わせて、場の値とスカラー解をセル単位で照合する。

## 5. 設定の誤記が計算や出力に与える影響を抑える

**読み込み時の挙動を確認済み。** [OpenFoamModel](../src/gridfoam/meta/config/base.py#L16) と [OutputConfig](../src/gridfoam/meta/config/control.py#L16) では未定義キーが無視される。[線形ソルバー設定](../src/gridfoam/meta/config/fvsolution.py#L77)は非有限の許容誤差を受け付ける。

| 入力 | 実際の挙動 | 対応 |
|---|---|---|
| `nOuterCorrector: 3` | 末尾の s がないため既定の 1 回になる | 正しいキー `nOuterCorrectors` と設定位置をエラーに示す |
| `overwriteFile: false` | `overwrite_file` が既定の true のままになる | 出力を作る前に拒否するか正式な別名として扱う |
| `tolerance: .inf` | 初期残差 1 の PCG が 0 反復で収束と判定される | 許容誤差・相対許容誤差・緩和係数で NaN と無限大を拒否する |

Git 管理下の YAML でトップレベルに `simulator` がある 49 件は現行モデルで読み込めた。一方、試験的に `GridfoamConfig.model_validate(data, extra="forbid")` を使うと 48 件が失敗した。`version` が 48 件、`fvSchemes.wallDist` が 16 件あり、YAML アンカー用の変数や `printCoeffs` も含まれる。重複を含む件数で、すべてが誤記という意味ではない。

まず出力・反復数・収束条件を厳格化する。次に [version の現行仕様](source/user_guide/configuration.rst#L45)やアンカー用変数の互換性を維持し、無効な設定には移行先を明記する。[ケース検証テスト](../tests/unit/test_case_configs.py#L19)には `assets/` と `tests/profile/data/` も加え、構文に加えて、読み込まれた反復数や上書きフラグが実際に反映されたことを検査する。

## 6. 再メッシュの成功と失敗を一貫して扱う

**失敗後の不整合を再現済み。** [動的チャネルのテスト](../tests/integration/runner/test_remesh.py#L23)と同じ 8×8×8 の設定で、厚さ方向を畳み込んだ格子の入口に `(8, 3)` の面別速度を指定した。`target_level=1` で `(0,0,0)` から `(0.5,0.5,1)` を細分化すると入口が 12 面に変わり、形状検査は意図どおり失敗した。しかし例外後の `grid_id` は 1、格子は 112 セル、`U` と `phi` は旧格子の 64 セルのままだった。

[CaseMesh.remesh](../src/gridfoam/runner/mesh.py#L184) が先に格子を更新し、[Simulation.remesh](../src/gridfoam/runner/simulation.py#L288) が後から[境界・場・モデルを再構築](../src/gridfoam/runner/_remesh.py#L19)する。更新途中の例外で新旧の状態が混在する。

- 新しい格子候補に対して境界検証・場の転送・モデル初期化を終え、成功時に格子、ID、状態、アルゴリズムをまとめて公開する。Fluxel セッションの内部状態を戻せるかは実装前に確認する。復元できない場合は失敗を明示し、再初期化するまで次のステップと出力を拒否する。
- 境界形状の不一致とユーザーの `algorithm_factory` の例外を試験する。成功時には全場が同一格子を参照し、ID は 1 回だけ増加し、履歴が再初期化されることを確認する。
- [最近傍転送](../src/gridfoam/core/fields/transfer.py)は既知の非保存方式である。上の例外処理と切り分け、[既存の転送検証](../verifications/consistency/remesh_transfer/run.py)で体積積分の変化を追う。保存的な転送の追加は必要精度と計算費用を確認して別途判断する。

## 7. 方程式の組み立てと拡張モジュールの契約を整理する

以下はコードの構造から見た改善候補。数値誤差が発生したと確認した項目とは分けて扱う。

| 対象 | 現状と改善案 | 回帰テスト |
|---|---|---|
| 運動量方程式 | [予測子](../src/gridfoam/algorithm/coupling/predictor.py#L34) で速度を境界補正した直後に [WeightedEquation.matrix](../src/gridfoam/equation/weighted.py#L69) が再度補正する。補正済みの場と組み立てた行列を一緒に返し、同じ状態から求解・拘束に進む | 組み立て前の補正は 1 回。求解後の補正は維持する。予測子の有無、圧力・体積力を除いた行列、固定セルと勾配を比較する |
| モジュールの初期化 | [Simulation.create](../src/gridfoam/runner/simulation.py#L210) はユーザーモジュールを受理するが、[equations 専用の初期化](../src/gridfoam/runner/_initialize.py#L44) は `initialize` を通らない。流れを必要とする拡張は準備時に理由を示して拒否し、単独方程式で利用できる拡張を明示する | 初期化と再メッシュで呼び出し順・回数を検査する。受理された拡張が黙って無視されないことを確認する |
| 演算子の重み | [熱](../src/gridfoam/algorithm/coupling/energy.py)・[乱流](../src/gridfoam/physics/turbulence/ras/two_equation.py#L164) は `context.operators` を渡すが、[ユーザー方程式](../src/gridfoam/runner/_equations.py#L151) は渡さない。[微分例](../examples/_differentiable.py#L118) は独自に初期化する。重みをサポートする入口を定義し、そこで方程式名・項名・スカラー形状を検証する | 重み 1 で従来解を再現し、重み変更時の出力と勾配を有限差分で確認する。未知の項名は準備時に検出する |

拡張時に検証する `scheme` と `solution` も実行時と揃える。[load_case](../src/gridfoam/runner/_loader.py#L24) は既定の離散化で検査し、[validate_modules](../src/gridfoam/runner/_validation.py#L77) は YAML のソルバー表を参照する。`Runner.prepare` で差し替えた離散化で `localEuler` が選ばれる場合は、組み込みの場についても `rDeltaT` の有無・次元を確認する。

## 8. 数値検証と性能測定を継続する

- **変更ごと**に静的検査、CPU テスト、上記の保存・階数・微分の小規模な回帰テストを実行する。コードカバレッジに加えて、セルごとの保存誤差、基準圧を変えたときの速度差、有限差分との勾配差を判定する。
- **定期実行**では下記の時間配分に沿ってケースを分け、コミット・入力・誤差・実行環境を保存する。[GitLab CI](../.gitlab-ci.yml#L117) の GPU ジョブはコメントアウトされている。GPU 環境が確保できる場合は CUDA 比較を定期実行し、実行件数ゼロと合格を区別する。
- **性能**は [motorBike の計測ケース](../tests/profile/README.md) を用いる。今回の CPU 1 スレッド、45,184 セル、SIMPLE 2 ステップ目の `cProfile` では、`index_add` 221 回、`torch.addmv` 320 回、`Tensor.item()` 735 回だった。CPU の集約処理と、[Krylov 法](../src/gridfoam/linalg/krylov.py#L254)・[残差評価](../src/gridfoam/linalg/performance.py#L442) のスカラー取得を調査候補とする。CUDA の同期待ち時間は未測定。
- 最適化の前後で、固定した格子・精度・スレッド数・許容誤差を使い、ウォームアップ後 5 回以上の中央値、ピークメモリ、反復数を記録する。格子生成と求解は分ける。収束・保存・勾配の基準を満たした上で、測定のばらつきを超える改善がある変更を採用する。

### CI での文書の検証と公開

**文書をビルドするジョブをパイプラインごとに 1 つにする。** [document-test](../.gitlab-ci.yml#L130) はマージ前の検証を担い、[pages](../.gitlab-ci.yml#L174) はテスト成功後に公開対象のコミットから文書を生成して公開する。両ジョブとも [`make document`](../Makefile#L73) で Sphinx の警告をエラーとして扱い、`GRIDFOAM_SKIP_VALIDATION_PLOTS=1` を維持する。ジョブ間で `docs/build/` を受け渡す必要はなく、`pages` は単独で再実行できる。

| 起動条件 | `document-test`（test） | `pages`（deploy） |
|---|---|---|
| マージリクエスト（MR） | ビルドを検証 | 実行しない |
| 保護ブランチへの push | 実行しない | ビルドして公開 |
| 保護タグ | 実行しない | ビルドして公開 |
| 非保護タグ | ビルドを検証 | 実行しない |
| ブランチを指定した手動実行 | 非保護の場合のみ検証 | 保護されている場合のみビルドして公開 |

[workflow.rules](../.gitlab-ci.yml#L14) が作成するパイプラインに対し、両ジョブの `rules` でまず MR を判定し、公開を除外する。残りは `CI_COMMIT_REF_PROTECTED` が `"true"` なら `pages`、それ以外なら `document-test` を実行する。将来追加する数値検証専用の定期実行では両方を除外する。

**タグでの PyPI 公開順序に注意する。** 現在は [deploy:wheel:tags](../.gitlab-ci.yml#L202) と `pages` が同じ `deploy` ステージにある。保護タグで `document-test` を省くと、文書のビルドが失敗しても PyPI への公開が進み得る。文書検証の成功を公開条件として維持するため、タグの変更と合わせて wheel の公開を `deploy` の後のステージに移す案とする。この場合、`pages` ジョブの失敗時も wheel の公開は止まる。

**完了条件**　上表の各条件で対象ジョブが片方だけ選ばれることを確認する。Sphinx の警告を含む変更で MR の検証が失敗し、タグでは PyPI 公開が開始されないことを、公開処理を無効化したテストで確かめる。

### 数値検証と CPU テストのタイムアウト対策

現在の[文書生成処理](source/_ext/validation_plots.py)で全件を再計算すると、検証 26 件と妥当性確認 10 件が直列で実行され得る。計算結果は文書ビルドから独立したジョブで検証する。以下は 2026-12-16〜17 にローカルで計測した結果に基づく提案で、CI 設定の変更は含まない。

| 実行の機会 | 検証する内容 | ローカル実測 |
|---|---|---|
| マージリクエストごと | [Poisson の解析解](../verifications/analytical/poisson/run.py) と [再メッシュ転送](../verifications/consistency/remesh_transfer/run.py) | 3.2 秒 + 3.7 秒 |
| 熱・浮力・連成の変更時 | [加熱キャビティ](../validations/heat/heated_cavity/run.py) | 26.2 秒 |
| 随伴・線形求解・SIMPLE の変更時 | [固定点随伴の有限差分比較](../verifications/gradients/adjoint_gradient/run.py) | 46.6 秒 |
| 手動または定期実行 | 全 36 ケースを分割して実行する。[埋め込み境界の精度](../verifications/order/immersed_boundary/run.py)など格子を大きくするケースは単独で時間を測る | 全件の時間は未測定 |

上の 4 ケースは、一時ディレクトリで `OMP_NUM_THREADS=1` と `MPLBACKEND=Agg` を指定し、各 `run.py` を別の Python プロセスで 1 回ずつ実行した。いずれも既存の数値判定に合格した。時間には Python の起動と図の生成を含む。依存関係の導入、Runner の待ち時間、成果物の転送は含まない。

1. **型検査とカバレッジを切り分ける。** [SIMPLE と PISO の勾配テスト 2 件](../tests/integration/runner/test_flow_problem.py#L157)で、実行時型検査と通常の行カバレッジ併用は 28.55 秒、型検査を保ち `COVERAGE_CORE=sysmon` にすると 17.25 秒。両者が記録した実行行の集合は一致した。型検査のみは 14.95 秒、通常の行カバレッジのみは 1.88 秒、双方オフは 1.51 秒。いずれも pytest の表示時間で各 1 回の測定。まず [cpu-test](../.gitlab-ci.yml#L103) の行カバレッジで計測方式だけを変えて比較し、実行時間がまだ長い場合はジョブを分ける。
2. **全件を実行する経路を確保する。** 現在の [workflow.rules](../.gitlab-ci.yml#L14) ではブランチ向けの `schedule` が許可されていない。まず手動起動でケース別に測り、定期化するときは専用の起動条件を追加する。定期パイプラインから通常の公開ジョブが起動しないようにする。ジョブ上限の 70% を目安に、実測が長い順に合計時間が短いグループへ割り振る。単独で上限に近いケースは解像度やパラメータ別に計算し、最後に全データを揃えて収束次数を判定する。

**導入時の確認事項**

- 既存の図を使った Sphinx のクリーンビルドは 49.9 秒、出力は 66 MiB だった。重複を省くとビルド 1 回分の Runner 使用量を削減できる。ほかのテストと並行して動くため、公開までの経過時間も計測する。
- ジョブを分ける場合は、既定テスト全件で行カバレッジ 90% を引き続き必須とし、実行時型検査は別ジョブでカバレッジを切って実行する。反復の長い固定点随伴テストを別グループに分ける。全グループのテスト ID の和集合が元の選択と一致することを検査し、型検査の対象漏れを防ぐ。分割によりジョブごとの上限に収められても、Runner の台数次第で全体の待ち時間は残る。
- 分離後のカバレッジ側をローカルで試した。項目 0 の 3 件だけ実行時に CPU を指定し、`OMP_NUM_THREADS=1`、`GRIDFOAM_RUNTIME_TYPE_CHECKS=0`、`COVERAGE_CORE=sysmon`、`--cov=src --cov-fail-under=90` で **2,421 件成功、行カバレッジ 96.66%、84.11 秒**。固定点随伴関連の上位 6 件が合計 39.84 秒を占めた。型検査付き全件の所要時間と実際の GitLab Runner での短縮率は未測定。

## レビュー時点の検証範囲（修正前）

Python 3.12.15、PyTorch 2.6.0+cu124、CUDA 利用不可のローカル環境で確認した。

- 既定の CPU テスト選択で `pytest tests -q --no-cov` を実行し、**2,418 件成功、3 件失敗、120 件選択外**。失敗した 3 件は項目 0 に記載した設定で個別に再試験し、すべて成功した。
- 実行時型検査と通常のカバレッジ計測を併用した全体テストは、実行時間が長いため途中で終了した。実行時型検査を有効にして連成・ユーザー方程式・再メッシュ・線形求解・随伴・乱流方程式に絞って再実行し、102 件が成功した。
- Ruff の通常検査・docstring 検査・整形検査、Pyrefly（エラー 0、抑制 71）、import-linter は通過した。
- GPU、全件の `make verification`・`make validation`、OpenFOAM との比較は実施していない。付録の再現手順は 12 条件すべてで実行し、項目 1 の表と照合した。

## 付録　項目 1 の再現手順

依存関係を導入したリポジトリのルートで実行する。STL は一時ディレクトリに作成し、各条件の最後に削除する。出力は順にアルゴリズム、θ、圧力固定セル、全線形求解の収束、最後の圧力残差、最大絶対発散。

```bash
OMP_NUM_THREADS=1 .venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.helpers.cases import build_flow_case
from tests.helpers.grids import immersed_plane_grid
from gridfoam.core.fields import require_boundary
from gridfoam.fv.operators.div import gauss_div
from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner import Runner


def check(root, theta, algorithm):
    dt = 1.0 if algorithm == "SIMPLE" else 0.05
    immersed_plane_grid(root, 8, theta)
    config = build_flow_case(
        root, resolution=(8, 1, 1), upper=(1.0, 0.1, 0.1),
        mesh_path=root / "plane.stl", algorithm=algorithm,
        end_time=dt, delta_t=dt,
    )
    data = config.model_dump(by_alias=True)
    sim = data["simulator"]
    sim["conditions"]["U"]["internal"] = [0.6, 0.0, 0.0]
    for name in ("U", "p"):
        sim["conditions"][name]["boundary"]["outlet"]["patches"].append("_default")
    for solver in sim["fvSolution"]["solvers"].values():
        solver["tolerance"] = 1e-12
    case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
    state = case.step(1, dt, dt, dt)
    div = gauss_div(state.phi.grid, state.phi)
    print(
        algorithm, theta, require_boundary(state.pressure).fixed_cells.tolist(),
        all(r.performance.converged for r in state.records),
        state.records[-1].performance.final_residual, div.abs().max().item(),
    )


for algorithm in ("SIMPLE", "PISO", "PIMPLE"):
    for theta in (0.30, 0.05, 0.03, 0.0):
        with TemporaryDirectory() as folder:
            check(Path(folder), theta, algorithm)
PY
```
