# 表 3 · 七个多分类数据集的名次

## 与 NeurIPS 2023 的 MLP 方法比较

总榜取七个数据集、六种扩列条件均有成绩的十个方法。第一列名次先在每组内排名，再按 42 组的平均名次排序。第二列按 42 组的平均测试准确率排序。组内准确率取原表精度（三位小数），同分并列。

| 方法 | 按平均名次排名 | 按平均准确率排名 |
|---|---:|---:|
| Deep Lasso | 1 | 2 |
| XGBoost | 2 | 7 |
| RF | 3 | 1 |
| AGL | 4 | 4 |
| 1L Lasso | 5 | 5 |
| LassoNet | 6 | 3 |
| Lasso | 7 | 6 |
| Univariate | 8 | 10 |
| No FS | 9 | 9 |
| Flow | 10 | 8 |

各条件使用该条件所有已报告的 MLP 方法。50% 有 11 个方法（含 AM 和 Flow），75% 有 10 个。

| 数据集 | 高斯 50% | 高斯 75% | 加噪副本 50% | 加噪副本 75% | 二阶乘积 50% | 二阶乘积 75% |
|---|---:|---:|---:|---:|---:|---:|
| ALOI | 11 | 9 | 11 | 8 | 10 | 9 |
| Covertype | 11 | 10 | 11 | 10 | 11 | 9 |
| Eye Movements | 11 | 8 | 11 | 8 | 9 | 4 |
| Gesture | 11 | 7 | 4 | 5 | 11 | 8 |
| Helena | 5 | 9 | 5 | 6 | 5 | 3 |
| Jannis | 10 | 8 | 8 | 6 | 10 | 7 |
| Otto | 9 | 7 | 9 | 7 | 11 | 6 |

Flow 每组用验证集从五个 MLP 配置中选优，测试使用一个种子。原论文使用 100 次超参数搜索和十次初始化。[NeurIPS 原表 1–3](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=7) · [逐项成绩](neurips.md) · [本地结果](../mlp_summary.json)

## 与 LassoFlexNet 论文表 7 的所有方法比较

原表 7 明确使用独立高斯扩列。每组将 Flow 插入原表的全部预测器，50% 共 22 个，含 FT-Transformer，75% 共 11 个。表 8 的表题与表注对输入类型的描述冲突，只对设置可核实的表 7 列名次。

| 数据集 | 高斯 50%（22 个方法） | 高斯 75%（11 个方法） |
|---|---:|---:|
| ALOI | 21 | 10 |
| Covertype | 22 | 11 |
| Eye Movements | 21 | 9 |
| Gesture | 21 | 8 |
| Helena | 15 | 10 |
| Jannis | 20 | 9 |
| Otto | 20 | 8 |

[LassoFlexNet 原表 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf#page=19) · [原表逐项核对](icml.md) · [Higgs 98k 二分类名次](../../../binary-main/table3.md)
