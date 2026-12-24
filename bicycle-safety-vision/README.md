# 自転車の前方映像を用いた歩行者の進路侵入予測

Windowsで録画映像を処理し、歩行者の動きから進路への侵入を予測します。

## 環境構築

プロジェクトのフォルダーで PowerShell を開きます。`setup.ps1` は既存のPythonパッケージを参照できる仮想環境を作り、不足する依存関係を仮想環境にインストールします。

```powershell
.\setup.ps1
.\.venv\Scripts\python.exe check_video.py --demo
```

`outputs\preview.mp4` を開くと、合成映像にフレーム番号を重ねた結果を確認できます。セットアップ中に外部配布元へ接続できない場合も、OpenCVとNumPyが既に使える環境なら、この動画確認コマンドを実行できます。

## 録画映像で歩行者を追跡・予測

録画を `data/raw/ride.mp4` に、COCO用YOLO重み（例 `yolo11n.pt`）をプロジェクト直下に用意します。

```powershell
.\.venv\Scripts\python.exe check_video.py --input data/raw/ride.mp4 --weights yolo11n.pt --model outputs/pedestrian-model/model.json --output outputs/ride_warnings.mp4
```

YOLOとByteTrackで歩行者を追跡し、足元の位置と移動速度から2秒以内の横断開始を推定します。学習済みモデルのスコアがしきい値以上になると、追跡枠の上に `PEDESTRIAN WARNING` を表示します。`--model` を省略すると、画面中央への接近を判定する従来の速度ルールを実行します。

- `data/raw/` に収録した元動画を置きます。
- `data/processed/` に生成したサンプル、抽出画像、ラベルを置きます。
- `outputs/` に可視化動画と実験の集計結果を出力します。

公開の [Cycling World Model Dataset](https://huggingface.co/datasets/georgiyozhegov/cycling) のハンドル搭載カメラ映像を `data/raw/cycling/` に保存しました。192×108、8 fpsの映像で録画処理を確認できます。

歩行者追跡の確認には [Intelのサンプル映像](https://github.com/intel-iot-devkit/sample-videos/blob/master/people-detection.mp4) も使用しました。入力は `data/raw/people-detection.mp4`、追跡結果は `outputs/public_people_tracking.mp4` です。

## 公開映像で横断開始の予測を評価

[JAAD 2.0](https://github.com/ykotseruba/JAAD/tree/JAAD_2.0) の注釈ZIPを `data/raw/jaad-2-annotations.zip` に保存します。`fetch_jaad.py` は [York Universityの公式配布ZIP](https://data.nvision2.eecs.yorku.ca/JAAD_dataset/) から指定クリップだけを取得します。

```powershell
.\.venv\Scripts\python.exe fetch_jaad.py video_0005 video_0015 video_0016 video_0017 video_0028 video_0036 video_0042 video_0043 video_0045 video_0046 video_0048 video_0053 video_0071 video_0087 video_0090 video_0093 video_0103 video_0105 video_0124 video_0128 video_0135 video_0223 video_0313 video_0332
.\.venv\Scripts\python.exe evaluate_crossing.py --model outputs/pedestrian-model/model.json --output outputs/pedestrian-model/jaad-video-evaluation
```

JAADの注釈付き歩行者軌跡を使い、横断開始前2秒以内に始まった警告を成功とします。対応する横断開始がなく、その後2秒分の注釈がある警告は誤警告、対応する警告のない横断開始は見逃しです。出力フォルダーにイベント別の `events.csv` と集計の `summary.json` を保存します。

映像を取得済みの24本（横断開始35件）では、学習済みモデルは成功13件、見逃し22件、誤警告19件でした。成功した警告は中央値で横断開始の0.90秒前でした。

## 歩行者の予測モデルを再学習

```powershell
.\.venv\Scripts\python.exe train_pedestrian.py
```

足元の画像座標と移動速度に基づくロジスティック回帰モデルです。JAADの公式動画分割で177本を学習、29本を警告しきい値の選択、117本をテストに使用します。学習・分割全体の評価にはJAAD 2.0の注釈ZIPを使用し、時刻換算は30 fpsです。モデルは `outputs/pedestrian-model/model.json`、従来ルールとの比較は同じフォルダーの `training_report.json` に保存します。

この公開映像での評価対象はJAADの横断開始です。自転車の実際の進路への侵入、安全な警告距離、追跡誤差を含めた性能を評価するには、自転車前方映像と進路侵入の時刻注釈が必要です。

## 自転車の進路侵入を注釈する

1. **進路を先に判断する。** 歩行者が接近する前の自転車の向き、移動、道路の形を見て、車体中心が通りそうな地面上の線を推定する。進路は線の左右に余裕を加えた帯とする。距離の尺度を確認できる映像では左右各0.75 mを試行値とし、画素幅は遠近に合わせる。分岐や急なカメラの傾きで境界を判断できない場合は、その区間を判定不能とする。
2. **歩行者の足元を見る。** 歩行中の人と自転車を押している人が対象。自転車に乗ったままの人は対象外。足が帯の外から内に入った最初のフレームを侵入開始として、直前と直後のフレームで確認する。路肩を並行して歩く人、進路の手前で止まる人は、足元が帯の外に確認できる区間を侵入なしとする。
3. **開始時刻が不明な場面を分ける。** 登場時点ですでに帯の内側にいる、足元が遮られる、進路境界が判断できない、あるいは切り出しの終端で確認が途切れる場合は、分かる範囲と理由を残す。侵入開始を特定できない区間は警告時間・見逃しの採点対象から除く。
4. **目視レビューを記録する。** 0始まりのフレーム番号、fps、元の録画ID、歩行者ID、判定、根拠を記録する。時間範囲の終端は含まない。候補の前後はコマ送りし、侵入開始を確定する際は判定を別のレビューでも確認する。学習済みモデルの警告は、目視注釈が終わってから照合する。

### 試行結果

公開の自転車前方映像14本（112秒、8 fps、192×108）を0.5秒ごとに目視し、判断に関わる3場面を連続フレームで確認した。[試行注釈](data/annotations/cycling-pilot.json) に各動画の結果と区間を記録した。路肩を並行して歩く人、乗車中の横断、撮影開始時の遮蔽を区別できた。今回の確認範囲では歩行者の進路侵入を確認できなかったため、陽性例の開始フレームの再現性と、実走でのKPI評価は保留とする。試行注釈は固定テストセットから除外する。

### 警告をコマ送りで確認する

録画処理に `--warnings-json outputs/ride_warnings.json` を追加すると、表示された警告を追跡IDと連続区間ごとに記録する。ログには0始まりの開始フレーム、終端を含まない終了フレーム、開始時の検出枠、元動画のfpsを含む。動画に重ねるフレーム番号は1始まり。

人物検出のしきい値は `--detection-confidence` で指定できる。既定値は `0.10`。値は警告ログにも記録される。試行映像で `0.25` を指定すると林道の警告は2件から1件に減り、路肩の警告は1件のままだった。見逃しへの影響は、陽性例を増やして評価する。

試行映像のうち3本で確認した。学習済みモデルは路肩で進路外を歩く人に1件、林道の路面を人物と誤検出して2件の警告を出した。従来の速度ルールでも、同じ林道路面の誤検出のうち1件で警告が出た。乗車中の自転車が横切る場面では両方式とも警告は0件だった。この確認結果は `outputs/cycling-pilot-audit/` にある。試行映像は場面を選んでいるため、件数は最終KPIの計算に使わない。

## 追加データで予測と人物検出を検証する

`data/raw/pie.zip` にPIEの公式リポジトリZIP、`data/raw/aura.zip` にAuRaの公開サンプルを含む公式リポジトリZIPを配置する。[PIE](https://github.com/aras62/PIE) · [AuRa](https://github.com/ovgu-mtk/aura_dataset)

```powershell
.\.venv\Scripts\python.exe compare_pie.py
.\.venv\Scripts\python.exe audit_aura.py
```

- **PIE**。公式の走行グループで学習16本・検証18本・テスト19本に分け、JAADとPIEを合わせた学習結果を比較した。PIEの検証データでしきい値を選んだ現行モデルでは、テスト189件で成功56件・見逃し133件・誤警告316件だった。追加学習では成功67件・見逃し122件・誤警告428件だった。両者のイベントF1はそれぞれ0.200と0.196だった。比較結果は `outputs/pie-comparison/report.json`、実験モデルは同じフォルダーの `model.json` に保存する。実車の進路横断ラベルと注釈付き軌跡を使う評価。
- **AuRa**。公開の前方カメラ画像6枚、歩行者枠14個でYOLO11nの人物検出を点検した。検出枠と正解枠のIoUを0.5以上とし、信頼度0.10では正しく検出10個・誤検出32個、0.25では正しく検出10個・誤検出8個だった。林道で過去に警告が出たフレームには信頼度約0.64の路面誤検出もあった。信頼度だけで抑えられるかは別の動画でも確認が必要。指標は `outputs/aura-audit/report.json` に保存する。

Natural Cycling Workloadは、全体ZIPから短い区間を切り出して注釈への適性を確認できる。切り出しにはFFmpegを使い、映像を横960ピクセルに変換する。[Natural Cycling Workload](https://zenodo.org/records/18662652)

```powershell
.\.venv\Scripts\python.exe fetch_natural_cycling.py 25_04_D_anonymized_cut 20 90 180
.\.venv\Scripts\python.exe fetch_natural_cycling.py 29_04_B_anonymized_cut 60
.\.venv\Scripts\python.exe fetch_natural_cycling.py 25_04_D_anonymized_cut 32 --duration 20
.\.venv\Scripts\python.exe fetch_natural_cycling.py 25_04_D_anonymized_cut 52
```

2走行から6区間、計約80秒を試行確認した。歩道を並行して歩く人や対向自転車を確認できた。交差点で頭が振れる区間や、ぼかしが進路・足元に重なる場面は判定の根拠が弱い。今回確認した範囲で、歩行者の侵入開始を確定できた事例は0件だった。区間ごとの記録は `outputs/natural-cycling-review/report.json` に保存した。

追加探索では3走行から12区間、重複を含む計約290秒を確認し、商店街で歩行者が進路を横切る1件を記録した。注釈は `data/annotations/natural-cycling-entry-pilot.json` に保存した。目視で推定した侵入開始は0始まりの284〜302フレームで、進路幅の計測と独立レビューは未実施。検出しきい値0.10、0.25の両方で、対象歩行者への最初の警告は320フレームだった。推定開始より約0.72〜1.44秒遅く、事前警告は両条件で見逃し。結果と警告動画は `outputs/cycling-threshold-pilot/` にあり、固定テストのKPIには含めない。

## 検出フィルターと予想進路の比較試行

車内写り込み・路面の誤検出除外、画像上の予想進路による警告と、同一映像での比較結果を [比較試行レポート](WARNING_PILOT.md) にまとめました。
