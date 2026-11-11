# Code tours

Install [CodeTour](https://marketplace.visualstudio.com/items?itemName=vsls-contrib.codetour) (`vsls-contrib.codetour`). The CodeTour view lists every tour by title, so each English tour sits next to its Japanese twin: `01 EN` then `01 JA`, and so on. `nextTour` stays inside one language. The workspace primary tour is `01 EN: Run a case`.

A step is tied to a string that occurs once in its file, rather than to a line number. Both languages use that same string.

## Users / 利用者

| EN | JA | What it covers |
| --- | --- | --- |
| 01 EN: Run a case | 01 JA: ケースを実行する | Lid-driven cavity, from YAML to VTK |
| 02 EN: Read a case file | 02 JA: ケース設定を読む | Which model validates `fluxel` and `simulator` |
| 03 EN: Use sensitivity and optimization | 03 JA: 感度解析と最適化を使う | Unrolled SIMPLE, and a fixed-point adjoint |

## Developers / 開発者

`04` is the map of the solver. Start at the tour that matches the change when the role is already clear.

| EN | JA | Who it is for |
| --- | --- | --- |
| 04 EN: Walk the packages | 04 JA: パッケージの歩き方 | Deciding which layer owns a change |
| 05 EN: Add a finite-volume scheme | 05 JA: 有限体積スキームを追加する | Convection, gradient, diffusion, and time schemes |
| 06 EN: Add a physical model | 06 JA: 物理モデルを追加する | Viscosity, turbulence, and heat |
| 07 EN: Add a pressure–velocity algorithm | 07 JA: 圧力速度アルゴリズムを追加する | Update order of SIMPLE, PISO, and PIMPLE |
| 08 EN: Implement derivatives and adjoints | 08 JA: 微分と随伴を実装する | Implicit linear-solve adjoint and the steady fixed-point adjoint |
