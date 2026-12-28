# Code tours / コードツアー

Open the repository root in VS Code, install [CodeTour](https://marketplace.visualstudio.com/items?itemName=vsls-contrib.codetour) and choose a numbered tour in the CodeTour view. Start at **01 EN** to run a case or **04 EN** to follow a step through the code. Run commands from the repository root. See the [Quickstart](../docs/source/user_guide/quickstart.rst) for installation and CPU settings.

VS Codeでリポジトリのルートを開き、[CodeTour](https://marketplace.visualstudio.com/items?itemName=vsls-contrib.codetour) をインストールします。CodeTourビューで、計算を始めるなら **01 JA**、実装を追うなら **04 JA** を選んでください。コマンドはリポジトリのルートで実行します。環境構築とCPU設定は [Quickstart](../docs/source/user_guide/quickstart.rst) にあります。

## Run and change a case / 計算を実行・変更する

| # | English | 日本語 | Example / 題材 |
| --- | --- | --- | --- |
| 01 | [Run your first simulation](en/users/01-run-a-case.tour) | [最初のシミュレーションを実行する](ja/users/01-run-a-case.tour) | Cavity → ParaView |
| 02 | [Change the case settings](en/users/02-case-configuration.tour) | [ケース設定を変更する](ja/users/02-case-configuration.tour) | YAML · `writeInterval` |
| 03 | [Differentiate flow and fit a parameter](en/users/03-sensitivity-optimization.tour) | [流れを微分してパラメータを最適化する](ja/users/03-sensitivity-optimization.tour) | `FlowProblem.solve` · `backward()` |

## Follow and extend the solver / 実装を理解・拡張する

| # | English | 日本語 | Example / 題材 |
| --- | --- | --- | --- |
| 04 | [Trace one simulation step](en/developers/01-architecture.tour) | [1ステップの計算が進む仕組み](ja/developers/01-architecture.tour) | `SimulationState` → `StepResult` |
| 05 | [Add a custom finite-volume scheme](en/developers/02-fv-schemes.tour) | [独自の有限体積スキームを追加する](ja/developers/02-fv-schemes.tour) | [`GaussMidpointGradient`](../examples/extending/fv_scheme/run.py) |
| 06 | [Add a custom physical model](en/developers/03-physics-models.tour) | [独自の物理モデルを追加する](ja/developers/03-physics-models.tour) | [`MixingLength`](../examples/extending/turbulence_model/run.py) |
| 07 | [Change the flow algorithm](en/developers/04-algorithms.tour) | [流れの計算アルゴリズムを変更する](ja/developers/04-algorithms.tour) | [`FrozenFlow`](../examples/extending/flow_algorithm/run.py) |
| 08 | [Understand automatic differentiation and adjoints](en/developers/05-adjoint.tour) | [自動微分と随伴法の実装を理解する](ja/developers/05-adjoint.tour) | [`FixedPointAdjoint`](../examples/optimize/simple_fixed_point.py) |

## Maintaining a tour / ツアーを更新する

Keep the English and Japanese steps in the same order. Use a unique definition or executable line for Python targets so editing a docstring leaves the tour intact. Follow the current language with `nextTour`, ending each sequence at 03 or 08. Run `uv run pytest -q tests/unit/test_code_tours.py` after editing.

日英で同じ順に同じ場所を案内します。Pythonの参照先には、説明文を編集しても変わらない関数定義や処理の行を選んでください。`nextTour` は同じ言語でつなぎ、03と08で各コースを終了します。編集後は `uv run pytest -q tests/unit/test_code_tours.py` で確認できます。
