# 直播与短视频 · 人物分割数据采集

为端侧背景替换筛选高清真人照片。保留全部可见人物和手持物，当前只做图级标签，不生成 Mask。

**首批 200 张**　189 张竖图 · 32 个署名 · 200 张原文件通过校验 · [图片预览](https://github.com/ZIRENLI-001/photo_dataset/tree/samples-200) · [汇总统计](reports/summary.json)

**扩采至 1000 张**　含首批 200 张，九类均达到配额。867 张竖图，原图短边至少 1282 像素。[查看扩采统计](reports/summary_1000.json)

其中 40 张为商品展示或试用，5 张有直播销售活动记录。两项均为额外场景标签。扩采覆盖三个站点，其中一个提供了 992 张，跨站泛化仍需验证。尚无图片完成商业训练授权核验。

## 采集流程

~~~mermaid
flowchart LR
    A[授权图片或视频] --> B[导入或抽帧]
    C[公开图片检索] --> D[许可初筛与下载]
    B --> E[清晰度与去重]
    D --> E
    E --> F[真人与内容初筛]
    F --> G[场景分类]
    G --> H[人工复核]
    H --> I[配额与预览]
~~~

- **程序** 检查分辨率、曝光、模糊和重复，用 YuNet 检测人脸，用 CLIP 建议三个场景标签。
- **Codex** 协助编写脚本、检查样片、定位误判和运行测试。本地运行无需 Codex。
- **审核人** 确认是真人、场景合适、无暴力血腥或裸露，并核实商业训练授权。未核实的图片仅作候选。

## 标签与配比

每张只用一个主标签计数，可附多个标签。目标 1000 张包含首批 200 张。

| 主标签 | 判定示例 | 占比 | 首批 | 最终 |
|---|---|---:|---:|---:|
| 手持物 | 手拿商品、手机或杯子 | 25% | 50 | 250 |
| 夜景弱光 | 夜市、暗室、低照度 | 15% | 30 | 150 |
| 多人 | 两人以上同框互动 | 15% | 30 | 150 |
| 遮挡 | 手、桌面或前景挡住身体 | 15% | 30 | 150 |
| 相似前背景 | 衣服、头发与背景同色 | 8% | 16 | 80 |
| 复杂光照 | 逆光、侧光、彩色光 | 7% | 14 | 70 |
| 特殊姿态 | 蹲、弯腰、侧卧 | 5% | 10 | 50 |
| 精细边缘 | 发丝、镜框、帽沿 | 5% | 10 | 50 |
| 动态 | 行走、跳跃、挥手 | 5% | 10 | 50 |

## 快速运行

在仓库根目录用 Python 3.12 和 uv 运行。输入、输出目录分开，新批次用新目录。

~~~powershell
uv venv --python 3.12
uv pip install -r requirements.txt
$py = ".\.venv\Scripts\python.exe"
& $py -m portrait setup
& $py -m portrait run ..\input --out ..\batch01 --limit 200
~~~

- 输入支持 JPG、MPO、PNG、WebP 和可解码视频。视频默认每 4 秒抽一帧，使用 --seconds 调整。
- 如需网络采集，将关键词每行一条写入仓库外的 queries.txt。可选 commons 或 flickr，后者通过 Openverse 检索。命令中的数量是上限，限流或素材不足时可能少于目标。
- 查看 index.html，在 review.csv 中填 keep 或 reject，修正 primary 和 tags，多标签用竖线分隔。复核导出只收录明确保留且通过去重、尺寸和配额检查的图。

~~~powershell
& $py -m portrait fetch --provider commons --queries ..\queries.txt --out ..\input --limit 300
& $py -m portrait run ..\input --out ..\reviewed --review ..\batch01\review.csv --limit 200
& $py -m unittest discover -s tests
~~~

## 代码与结果

| 路径 | 作用 |
|---|---|
| portrait/sources.py、media.py | 公开图片采集、本地导入和视频抽帧 |
| portrait/classify.py、models.py | 模型下载校验与场景建议 |
| portrait/core.py、preview.py | 质量检测、去重、配额和本地预览 |
| portrait/evaluate.py、tests/ | 效果评估与回归测试 |

**大图处理**　有 1 张原图超过默认的 6500 万像素上限。重新运行筛选时可使用对应高清缩图，保留原文件用于归档。

**测试范围**　同批 200 张中，自动首选命中 102 张，前三建议覆盖 158 张。20 张重复推理全部一致，缩小后 16 张首选不变。相似前背景 16 张首选均未命中，须人工复核。首批来自同一下载站点，跨站效果尚未验证。

**发布范围**　主分支只放代码、文档和汇总。samples-200 分支提供等比缩小的预览图和[逐图署名、许可与原图链接](https://github.com/ZIRENLI-001/photo_dataset/blob/samples-200/credits.csv)。原文件和模型留在本地。开放版权许可不能替代肖像与商用训练授权。展示商品的照片不能直接标为直播带货。
