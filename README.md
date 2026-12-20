# 人类客体皮层（LOC 与 VVC）剥离视觉与显性分类后的跨被试跨图片概念不变性表征研究

---

## 摘要

在物体视觉表征研究中，若两位被试观看完全相同的自然图像刺激，跨被试脑活动一致性往往混杂着“图像特异性物理细节（如特定光照、背景布局与构图视角）”以及“显性上位名词分类标签”的共同影响。为严格分离单张照片视觉共鸣与真正脱离具体图像样本的概念级皮层组织，本研究基于 **THINGS-fMRI 数据库**（3 名健康成年被试，720 个物体概念 × 每概念 12 张独立自然照片），构建了 **Cross-Exemplar（跨被试 + 跨完全不重叠图片子集）** 实验与计算框架。

具体而言，将每个概念的 12 张训练图像随机对半切分为互不重叠的 **Set A（4,320 张）** 与 **Set B（4,320 张）**。研究聚焦于外侧客体形状核心区 **外侧枕叶复合体（LOC, 双侧 `lLOC | rLOC`）** 与前端腹侧整合区 **腹侧视觉复合体（glasser-VVC）**，并以初级视皮层（`V1`）作为个体低级视觉基线。

全流程严格在纯样本外交叉验证下推进：
1. **分半独立剥离与完备性审计（Phase 1 & 2）**：分别使用各半集对应的 `V1`、`DINOv2`（无文本自监督视觉模型三层拼接）以及显性上位名词标签 `THINGS-53`，通过 5 折嵌套对偶 Banded Ridge 独立剥离每套数据。反向多元线性解码（`THINGS-53` 全部 `0/53` 类、`DINOv2/V1` Top-10 PC 全部负 $R^2$）、24 条跨被试去均值 `V1` RDM 对称检验（$p \ge 0.44$）及 12 组非线性 RBF 审计（额外 $R^2 < 0$）全部通过，确认主残差零已知表征泄漏。
2. **同图 vs 跨图双分离（Stage 3）**：在全 15 组对照配对（6 组跨人同图、6 组跨人跨图、3 组同人跨图）上开展独立 `CV-PLS` 轴提取（不借助任何外部模型）。结果表明：`LOC` 第 2 轴在跨不同照片后彻底归零（同图 $r=0.1075, q=0.037$ vs 跨图 $r=-0.0568 \sim +0.0293$，不显著），证实其为单张刺激照片特异的构图细节；而 **`LOC` 第 1 轴（全部 6/6 跨图配对 $K_{\text{sig}}=1, r=0.1155 \sim 0.2097, q \le 0.0332$）与 `VVC` 第 1 轴（全部 6/6 跨图配对 $K_{\text{sig}}=1, r=0.1183 \sim 0.2003, q = 0.0332$）在跨完全不同照片后依然稳健留存**。非线性流形检验（含 `Unit-L2` 消融）及双门槛离散聚类均表明该跨图残余呈连续单峰线性梯度。
3. **跨照片轴的视觉与语义归因（Phase 4）**：针对去噪后的 6 对跨图共识主轴，分层视觉模型 `Vis_All`（`ResNet50 L1-L4 + CLIP-Image`）解释了 `21.3%`（LOC）与 `19.8%`（VVC）的方差；两步正交增量证实，在控制 `CLIP_Text` 后 `CLIP_Image` 仍具正向增量（`+2.1% / +1.7%`），而在控制视觉模型后，`THINGS-66`、`SBERT` 与 `CLIP-Text` 的独立语义增量**全部严格为负**；`LOC` 原本显著命中的 `4 / 66` 个 `THINGS-66` 行为维度在扣除视觉模型后全部归零（`0 / 66`），`VVC` 则在剥离前即为 `0 / 66`。剥离全部视觉与语义模型后，约 `80%` 的跨照片全脑区 RDM 一致性依然显著留存（$p = 0.001$），且留存核心极端概念词无可归纳的传统语言语义主线。

**最终结论**：人类客体皮层（LOC 与 VVC）中确实存在一种**跨越不同自然照片刺激、跨被试稳定泛化的连续线性梯度**；但该表征既不被显性分类（`THINGS-53`）和行为维度（`THINGS-66`）覆盖，亦无法由语言嵌入（`SBERT / CLIP-Text`）解释，提示其代表了客体皮层固有的、独立于具体成像样本与语言符号的非语言连续生态/物理形态组织。

---

## 1. 实验范式与脑区筛选依据

### 1.1 数据与试验设计
* **数据集**：THINGS-fMRI（Hebart et al., 2023, *eLife*），包含 3 名被试（`sub-01, sub-02, sub-03`），每人完成 12 个扫描会话。
* **实验任务**：被试在扫描期间保持中央注视，执行与物体类别及语义无关的**偶发人工合成图像检测任务（Oddball / Catch-trial detection）**；对 8,640 张日常物体自然照片（720 概念 × 12 张，每张呈现 `500 ms` + 注视 `4,000 ms`）仅处于被动观看状态。
* **跨照片切分（Set A vs Set B）**：严格限定 `trial_type == 'train'`（验证 3 名被试的 8,640 个刺激文件名 100% 一致），以固定随机种子 `42` 将每个概念的 12 张自然照片对半分为 **Set A（6 张）** 与 **Set B（6 张）**，各自求平均生成 `(720, V)` 概念表征矩阵（双半集均值误差 $< 1.5 \times 10^{-8}$）。

### 1.2 脑区信噪比筛选结果（`results/00_roi_selection/roi_snr_3subjects_comparison.csv`）
| 皮层分区 | 定义方式 | 体素数 (`sub01 / sub02 / sub03`) | 噪声上限中位数 (`nc_testset`) | 纳入决策 |
|---|---|---|---|---|
| **前额叶 (PFC)** | `glasser-44+45+47l`, `OFC` | `1,224~1,729 / 1,079~1,526 / 1,035~1,480` | `0.0% ~ 2.2%` (`sub03=0.0%`) | 排除（被动任务未激活+磁敏感伪影） |
| **前颞叶 (ATL)** | `glasser-TE1a+TE2a`, `TGd+TGv` | `692~2,546 / 696~3,009 / 608~2,732` | `0.0% ~ 0.6%` (`sub03=0.0%`) | 排除（严重信号衰减 dropout） |
| **`LOC`** | 功能局部定位 (`lLOC \| rLOC`) | **`2,700 / 1,175 / 423`** | **`15.8% / 17.5% / 9.5%`** | **主选区**：通用客体核心区 |
| **`glasser-VVC`** | 解剖图谱腹侧复合体 | **`807 / 654 / 711`** | **`6.5% / 6.7% / 7.3%`** | **对照区**：三被试最均衡的高阶腹侧客体区 |
| **`V1`** | 初级视皮层 | `1,049 / 1,104 / 839` | `17.1% / 17.0% / 9.8%` | **剥离基准**：受试个体初级视觉控制 |

---

## 2. 全流程核心实测结果

### 2.1 Phase 1 & Phase 2: 分半独立剥离与完备性审计
* **样本外剥离表现（`V1_split + DINOv2_split + THINGS-53`）**：
  * `LOC` Global OOS $R^2$（Set A / Set B）：`sub01 = 0.0926 / 0.0894`、`sub02 = 0.0775 / 0.0742`、`sub03 = 0.0660 / 0.0618`。
  * `VVC` Global OOS $R^2$（Set A / Set B）：`sub01 = 0.0371 / 0.0388`、`sub02 = 0.0311 / 0.0322`、`sub03 = 0.0670 / 0.0649`。
* **Phase 2 完备性全 12 组审计汇总（`results/02_phase2_audit/`）**：
  * `THINGS-53` 反向解码：AUC $>0.55$ 类别数在两个脑区全部 `12` 组矩阵均为 **`0 / 53`**，最大全局 $R^2 = -0.00372$（LOC）/ $-0.00356$（VVC）。
  * `DINOv2` & `V1` Top-10 PCs 反向解码：最大平均 $R^2 = -0.00785$（LOC）/ $-0.00786$（VVC）。
  * 24 条跨被试去均值 `V1` RDM：$p \ge 0.442$（LOC）/ $p \ge 0.657$（VVC）。
  * 12 组非线性 RBF 审计（`rbf_3block_product` & `rbf_dinov2_only`）：额外全局 $R^2 \in [-0.00977, -0.00724]$，高预测体素占比 `0.00000`。

### 2.2 Stage 3: 同图 vs 跨图双分离、结构辨识与非高斯体检（`results/03_stage3_structure/`）
* **全 15 组配对全局残余 RDM（1,000 次 Mantel 置换，全部 $p = 0.001$）**：
  * **`LOC`**：同人跨图（3 组）均值 $r = 0.0399$；跨人同图 6v6（6 组）均值 $r = 0.0354$；**跨人跨图 6v6（6 组）均值 $r = 0.0257$（留存 `72.6%`）**。
  * **`VVC`**：同人跨图（3 组）均值 $r = 0.0148$；跨人同图 6v6（6 组）均值 $r = 0.0141$；**跨人跨图 6v6（6 组）均值 $r = 0.0126$（留存 `89.6%`）**。
* **独立 `CV-PLS` 显著轴与双分离检验（300 次置换 + BH-FDR）**：
  * `LOC` 同图对照 `sub01_A vs sub02_A` 检出 **`K_sig = 2`**（`r = 0.2163, 0.1075`, $q \le 0.0373$）；
  * **`LOC` 全部 6 组跨照片配对一致检出 `K_sig = 1`**（`r = 0.1972, 0.2097, 0.2091, 0.1791, 0.1666, 0.1155`, 全部 $q \le 0.0332$），而 **`Axis 2` 彻底跌零（`r = -0.0568 ~ +0.0293`, $q = 0.34 \sim 0.89$）**；
  * **`VVC` 全部 6 组跨照片配对同样一致检出 `K_sig = 1`**（`r = 0.1784, 0.1710, 0.2003, 0.1870, 0.1659, 0.1183`, 全部 $q = 0.0332$）。
  * 6 组跨图配对内部对齐后（无外部对齐），`labeled_592` 内部相关在全部配对中稳定保持正显著（`LOC: 0.1060 ~ 0.1835`；`VVC: 0.1124 ~ 0.1843`）。
* **局部 `k-NN`、非线性流形与离散聚类**：
  * `LOC` 跨图 `k=5` 局部近邻富集 `1.40x ~ 1.64x`，扣除 `PLS Ax1` 后仍余 `1.29x`（$q=0.004$）；`VVC` 扣除 1 轴后全尺度归零。
  * 扣除 `PLS Ax1` 后的非线性流形检查（含 `Unit-L2` 消融）中，`RBF KCCA` 与线性结果几乎重合（`LOC delta = +0.0037 / +0.0057`，`VVC delta = -0.0035 / -0.0034`），不支持弯曲非线性流形。
  * 聚类双门槛检验中，8 组测试有 7 组判定为 `continuous_gradient_not_discrete` 或 `no_replicable_clusters`（仅 `LOC 1B-2A KMeans` 呈边缘 `Sil=0.579, p=0.010`，但其 `ARI=0.014`，同一数据的 `Ward p=0.915` 且 1D 峰度 `0.112, p=0.552`，属连续单峰正态分布的随机波动）。

### 2.3 Phase 4: 视觉与语义模型归因及极端词筛选（`results/04_phase4_attribution/`）

#### （1）单模型解释方差（6 对跨图共识主轴 Global OOS $R^2$）与两步增量
| 模型 | `LOC_CrossEx_6PairConsensus` | `VVC_CrossEx_6PairConsensus` |
|---|---:|---:|
| `ResNet50_L1L2` (中浅层物理纹理) | `0.0674` | `0.0232` |
| `ResNet50_L3L4` (高层有监督视觉) | `0.1652` | `0.1330` |
| `CLIP_Image` (图文多模态图像侧) | `0.1742` | `0.1612` |
| **`Vis_All` (`ResNet50_All4 + CLIP_Image`)** | **`0.2130`** | **`0.1977`** |
| `RBF_Vis_Joint` (非线性多核视觉) | `0.1760` | `0.1719` |
| `CLIP_Text` (多模态文本侧) | `0.0715` | `0.0759` |
| `THINGS66` (行为心理维度) | `0.0773` | `0.0313` |
| `SBERT` (词汇释义语言嵌入) | `0.0228` | `0.0131` |

* **两步正交增量**：控制 `CLIP_Text` 后，`CLIP_Image` 仍具有正向增量（`LOC: +0.0210`, `VVC: +0.0169`）；而控制 `ResNet50_L3L4`、`CLIP_Image` 或 `Vis_All` 后，`THINGS-66`、`SBERT`、`CLIP-Text` 的增量 $R^2$ **全部严格为负（`-0.0197 ~ -5.9e-7`）**。
* **`THINGS-66` 命名维度反转**：`LOC_CrossEx_6PairConsensus` 在剥离前命中 `4 / 66` 个维度（最高 `#30 body part-related`, $R^2 = 0.0519, q = 0.022$），扣除 `ResNet50_L3L4`、`CLIP_Image` 或 `Vis_All` 后全部归零（**`0 / 66`**）；`VVC` 则从始至终为 **`0 / 66`**。
* **全脑区留存**：剥离全套视觉与语义模型（`After_Full_Vis_plus_Sem`）后，全 6 组跨照片 RDM 仍保持 `LOC mean r = 0.0314`、`VVC mean r = 0.0199`（全部 $p = 0.001$）。

#### （2）跨图共识轴 `Raw Top-10` vs `Post-Vis` 留存极端概念词
* **`LOC Ax1` 负端**：`Raw Top-10`（`lingerie, hip, chest1, retainer, prism, wooden_leg, airbag, fig, garter, tadpole`）$\xrightarrow{\text{剥离 CLIP+ResNet50}}$ **留存 `6/10`**（`lingerie, fig, hip, chest1, prism, airbag`）
* **`LOC Ax1` 正端**：`Raw Top-10`（`fire, bamboo, scaffolding, parsley, guardrail, clipboard, flashbulb, fence, altar, popcorn`）$\xrightarrow{\text{剥离 CLIP+ResNet50}}$ **留存 `5/10`**（`fire, flashbulb, clipboard, guardrail, bamboo`）
* **`VVC Ax1` 负端**：`Raw Top-10`（`prism, wooden_leg, waffle_iron, tattoo, wand, sim_card, lingerie, fig, retainer, footbath`）$\xrightarrow{\text{剥离 CLIP+ResNet50}}$ **留存 `5/10`**（`fig, wand, waffle_iron, prism, wooden_leg`）
* **`VVC Ax1` 正端**：`Raw Top-10`（`hand, speaker, christmas_tree, jersey, boy, couch, elephant, fire, parsley, paper`）$\xrightarrow{\text{剥离 CLIP+ResNet50}}$ **留存 `3/10`**（`jersey, hand, speaker`）

---

## 3. 仓库结构与一键复现流水线

```text
THINGS_CrossExemplar_ObjectRep/
├── README.md                                  # 项目完整研究报告与复现说明
├── .gitignore                                 # 自动忽略大体积 .h5/.npz/.npy 及版权原图
├── requirements.txt                           # Python 环境依赖快照
├── configs/
│   └── project_config.py                      # 全局统一路径、随机种子、配对与超参配置
├── scripts/                                   # 端到端顺序可复现脚本 (01 - 08)
│   ├── core_utils.py                          # 纯 NumPy 核计算、G_XY PLS、Procrustes 与 Mantel 库
│   ├── 01_roi_screening_and_fmri.py           # Set A/B 切分与三被试脑数据流式提取
│   ├── 02_extract_visual_features.py          # Set A/B 分离提取 DINOv2、ResNet50 L1-4 与 CLIP-L/14
│   ├── 03_phase0_align_metadata.py            # uniqueID 主键对齐与 THINGS-53 满秩冻结
│   ├── 04_phase1_banded_strip.py              # 嵌套 5 折三块 Banded Ridge 剥离回归
│   ├── 05_phase2_purity_audit.py              # 反向解码、跨被试 V1 RDM 与全 12 组 RBF 审计
│   ├── 06_stage3_structure.py                 # 15 对 RDM、6 组独立 CV-PLS、k-NN、流形与聚类
│   ├── 07_phase4_attribution.py               # 分层归因、两步增量、66 维命名与极端词筛选
│   └── 08_build_montages.py                   # 抽取极端概念 Set A/B 原图并制作汇报 Montage
├── data/metadata/                             # 720 概念轻量刺激与分类元数据 (不含版权原图)
└── results/                                   # 全流程统计检验 CSV、JSON 与可视化图表
    ├── 00_roi_selection/                      # ROI 盘点与 3 被试信噪比筛查表
    ├── 01_phase1_stripping/                   # 双半集剥离 OOS R2 汇总
    ├── 02_phase2_audit/                       # 反向解码、V1 RDM 与 12 组 RBF 审计表
    ├── 03_stage3_structure/                   # 15 对 RDM、CV-PLS、k-NN、流形、聚类及图表
    └── 04_phase4_attribution/                 # 竞争模型归因、两步增量、极端词汇总及图表
```

### 按序复现指令
```bash
pip install -r requirements.txt
python scripts/01_roi_screening_and_fmri.py
python scripts/02_extract_visual_features.py
python scripts/03_phase0_align_metadata.py
python scripts/04_phase1_banded_strip.py
python scripts/05_phase2_purity_audit.py
python scripts/06_stage3_structure.py
python scripts/07_phase4_attribution.py
python scripts/08_build_montages.py
```

---

## 4. 版权与合规声明
本项目严格遵守 THINGS 数据库原始图像使用许可（`LICENSE`）。GitHub 公开仓库中不包含受版权保护的原始自然图像文件（`.jpg`）以及单被试原始体素级大矩阵文件；所有分析结论均可通过本仓库代码与公开数据源（Figshare `43635873`, OSF `jum2f`, `ViCCo-Group/dimpred`）完整复现。
