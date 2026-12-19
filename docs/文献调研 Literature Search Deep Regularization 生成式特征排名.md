# 文献调研 Literature Search Deep Regularization 生成式特征排名

## 当前判断

**直接用生成目标选原始列有两条近路。** 一条把全局选列器和生成模型一起训，选中的原始列负责重构或解释整行。AEFS、IP-CAE 和 DGA 是最接近的重构型对照，Law 等人的混合模型则把原始列是否参与生成结构写成显式概率参数。另一条先拟合可处理缺失列的概率模型，再比较加入每一列后对同一组隐藏列的预测改善。EDDI 的 Partial VAE 与 SING 提供最直接的参考，ACFlow 可以直接算条件似然。[AEFS][aefs] · [IP-CAE][ipcae] · [DGA][dga] · [Law 等][law] · [EDDI][eddi] · [ACFlow][acflow]

在本项目里，**要先选定「特征重要」的含义**。输入门控回答哪些观测列提供生成模型要用的信息，解码端门控回答哪些观测列受到共同潜因子的解释，条件增益回答多看到哪列能改善指定隐藏列的预测。三种分数都可只依赖 $X$，但具体下游任务的标签相关性需要单独评价。现有 Ring/XOR 的所有输入列同分布且彼此独立，因此只能验证无标签方法在该数据上能否建立生成模型、导出排名，以及排名与监督结果的差异。[本项目 VAE 实测](<记录 Records/研究记录 Research Record/2026-11-30 512维 VAE 特征选择.md>)

## 范围与检索

截至 2026-11-30。沿既有重构、图方法和条件预测调研，补检 `probabilistic unsupervised feature selection`、`feature saliency mixture models`、`generative variable selection`、`sparse decoding VAE`、`arbitrary conditional likelihood` 和 `tabular diffusion imputation`。核查论文的选择单位、是否需要标签、分数或预算以及实验指标。纯特征提取、生成子集后由监督模型评价的方法作为邻近方向。正文只讨论文献证据和已有实验，不引入新的数据设置。[调研大纲](<调研大纲 Outline Deep Regularization 生成式特征排名.md>)

## 生成目标怎样连到原始列

### 从少数原始列重构全部输入

AEFS 用确定性自编码器重构整行，并按原始输入列对编码器首层权重施加组稀疏，列组范数直接形成分数。QuickSelection 从稀疏的去噪自编码器训练出发，按首层每个输入节点的相连权重绝对值之和给出全列排名。与现有 $A_j|g_j|$ 最接近的对照是 AEFS 的列组正则，而 QuickSelection 可以核对换成首层连接强度后，排序是否改变。这两者都以重构误差训练。AEFS 在 ISOLET、PCMAC 和 MNIST 等七个数据集上比较聚类和分类，在多个保留数与参数上报告最优成绩。该结果不能直接与冻结预算和真值 Recall@k 的记录比较。[AEFS §2–4][aefs] · [QuickSelection §3、§5.3][quickselection]

CAE 用 $k$ 个 Concrete 选择单元从输入中选择原始列，再让解码器重构完整输入。它在 MNIST、ISOLET 等数据上比较重构，并另外评价下游分类。每次训练由 $k$ 定预算，天然输出一个子集。多组 $k$ 的结果是否嵌套，需要独立检验。IP-CAE 将选择器参数改为可学习嵌入及共享映射，指出多个单元选中同一列与训练不稳定相关，并比较了重构、分类和训练行为。DGA 则用松弛 Bernoulli 随机 gate 和双层重构目标做联合选择，是「把现有 gate 的任务损失换成重构」最接近的已发表先例。DGA 的核查范围为摘要与出版商方法摘录，原文的具体基准、正则和排名读出仍需复核。[CAE §3–4][cae-pdf] · [IP-CAE §2、§4][ipcae-pdf] · [DGA 出版页][dga]

重构会奖励能帮助预测许多列的代理，也会奖励自身难以重构、但占较大损失的变量。高方差独立噪声可能吞掉重构预算，标准化只能处理其中的量纲问题。因此，若研究问题是「列 $j$ 告诉了我们多少关于**其他**列的信息」，评估时应该用一组两边都不提供的目标列，跳过输入复制收益。这是由目标定义推得的项目设计选择。[LS-CAE §6.1][lscae]

### 让每列在概率模型里有一个选择变量

Law、Figueiredo 与 Jain 的混合模型为每个原始列引入一个相关性指标。指标打开时，该列由随潜在簇变化的分布解释。指标关闭时，所有簇共享同一个该列的背景分布。模型训练时用 EM 联合估计簇和一列一个的 saliency，并用最小描述长度准则约束模型复杂度。Guan、Dy 与 Jordan 把选择变量放进层级 Beta–Bernoulli 先验和 Dirichlet process mixture，能表达全局共享与每个簇有不同的相关列。Raftery 与 Dean 从另一个角度用近似 Bayes factor 比较候选列能否为混合模型提供额外聚类信息。这类方法的选择是「哪列有助于解释潜在簇」，即使没有任务标签，簇模型仍给出了结构定义。[Law 等 §3–5][law] · [Guan 等 §3–5][guan] · [Raftery 与 Dean §2–3][raftery]

Sparse VAE 把稀疏放到生成端。对每个观测列 $j$，用掩码向量 $w_j$ 选择哪些潜因子进入它的解码函数。原文的输出是一张「观测列 × 潜因子」载荷图，主要问题是识别潜因子并重构数据。它给出了有条件的可辨识结论，其中每个因子需要合适的 anchor features。若项目想直接学习一个原始列的生成重要性，可以从这张图汇总每行，或者给每列保留一个共同结构与背景分布之间的选择变量。两种都是基于论文的适配，仍需定义分数及验证列选择质量。[Sparse VAE §2–4][sparsevae]

### 保留样本几何或相关组的对照

Laplacian Score 给每列一个分数，以局部邻域是否得到保留作为标准。DUFS 让建图和选列共同更新，缓解高维噪声使全输入近邻失真的问题。LS-CAE 同时利用重构与图目标，原文在带有复制真特征及相关干扰的 two moons 上直接评估支持恢复。作者观察到，只用重构容易被可重构的干扰吸引，只用图目标又可能保留同一真特征的两个副本。AAAI 2026 的 GroupFS 进一步在样本和特征两类图上联合发现并选择组，是结构基准的有用对照。GroupFS 的一种自适应预算对照按聚类准确率选择预算，要与固定预算的无标签排名分开解读。这类方法共同依赖的假设是，目标信息体现在局部几何或共同变化中。[Laplacian Score 原论文][ls] · [DUFS §3–4][dufs-pdf] · [LS-CAE §6.1][lscae] · [GroupFS §5 和表 2][groupfs]

### 训练条件生成模型，再量化原始列的增量

EDDI 的 Partial VAE 可以接收不同的已观测列子集。原论文针对已指定的目标列选择下一次测量，主方法随样本更新，SING 对不同样本的目标信息增益取平均，形成一个全局获取顺序。原文的 SING 使用测试特征行聚合顺序。本项目若采用这个思想，应在训练折内部留出校准行生成顺序，再在外折固定评价。若希望第一阶段完全无标签，可把目标定义为同一行里共同隐藏的普通特征列。VIME 的掩码重构是这类训练协议的近邻，它原本学习表格表征并验证下游预测表现。[EDDI §3–4 与 SING 实现][eddi-pdf] · [EDDI 官方代码][eddi-code] · [VIME §4][vime-pdf]

VAEAC 直接针对不同掩码训练条件 VAE，能从 $p(X_T\mid X_S)$ 采样，训练时使用条件变分下界。ACFlow 的流模型可以输出指定掩码下的条件对数似然，因此加入候选列前后可以直接比较 NLL。TabDiff 可以给混合类型的表格做条件缺失值补全，原论文评价生成和插补，连续损失和分类打分需要另定义，才能把它接成列选择器。这几种方法回答生成器如何建模，特征选择还需要明确打分方式和预算。[VAEAC §4–5][vaeac] · [ACFlow §3–4][acflow-pdf] · [TabDiff §3–4][tabdiff-pdf]

设 $S$ 是已给模型的列，$T$ 是两次预测中公共的隐藏目标列，且 $T\cap(S\cup\{j\})=\varnothing$。在未参与训练的行上计算

$$s_j=\mathbb E[\ell(X_T,\widehat p(X_T\mid X_S))-\ell(X_T,\widehat p(X_T\mid X_{S\cup\{j\}}))],$$

其中期望覆盖样本、上下文大小与掩码。用同一对 $S,T$ 做两次预测，保证 $X_j$ 始终不进入目标。若模型是正确的条件分布、掩码独立抽取且损失为负对数似然，固定 $S,T$ 的总体差值就是 $I(X_j;X_T\mid X_S)$。实际模型只能估计条件预测增益，模型误差、掩码协议、特征相关性及预算都会影响排序。先用固定掩码的真实验证损失和简单的线性条件预测基线判断是否需要 VAE。

## 生成式 Feature Ranking 的读出

本项目的 ranking 接口是**一次拟合得到全部原始列各一个分数**，同一份排序可以读取不同的 Top-$k$。文献中要分别核对分数、选列顺序与选定子集。

| 方法 | 原论文的读出 | 对本项目的意义 |
| --- | --- | --- |
| AgnoS-S | 无标签自编码器给每个输入乘一个可学习系数 $a_j\in[0,1]$，加 L1 后直接按 $a_j$ 排所有列 | 结构上最接近 `输入 → gate → 编码器`。它每轮归一化编码器权重，本项目可以用它对照直接排 gate 与排有效输入幅度的区别。[§2.4–2.5][agnos] |
| QuickSelection | 一次训练去噪自编码器，按每个输入节点相连权重绝对值之和排所有列 | 是只读首层权重、不额外学习 gate 的无标签排名基线。[§3][quickselection] |
| Law 等的概率 saliency | 每个原始列一个模型估计的相关概率 | 可直接降序排列，排序的含义限于混合模型定义的潜在簇结构。[§3–5][law] |
| EDDI 的 SING | 对样本平均目标信息增益，每选入一列后重新计算下一步，得到一个全局获取顺序 | 有统一顺序，但单列价值随已选集合而变。若要做可并列比较的静态全列分数，应固定掩码采样规则，用同一批隐藏目标排除候选列自身，并在训练折内估计平均条件预测增益。[§3–4][eddi-pdf] |
| Concrete Autoencoders／IP-CAE | 按给定预算 $k$ 学出选择单元与原始列的对应关系 | 直接对照相同预算下的子集。不同 $k$ 的最优子集可以不嵌套，跨预算拼成一个完整排名需要单独定义读出。[CAE §3][cae-pdf] · [IP-CAE §2][ipcae-pdf] |

项目可直接用已有数据和分折复用两种排名评价。先冻结训练折产生的一份排序，在外折比较不同 $k$ 下的隐藏列预测，以随机顺序和原始列基线为参照。需要衡量对任务是否有用时，再用同一份排序生成 Top-$k$，统一下游模型和标签预算。Petković 等人的原论文给出了无标签全列排名的跨预算评价范例，也观察到提高 $k$ 后下游误差可能回升。在 Ring/XOR 上，标签真值的 AP 与 Recall@k 单独报告，避免把拟合 $P(X)$ 和恢复 $y$ 的支持混为一谈。[无标签 Feature Ranking 的评价协议及图 5][unsupervised-ranking]

## 如何用项目现有数据读这些结果

| 在文献中比较的做法 | 一列的分数来自哪 | 用现有数据评测什么 |
| --- | --- | --- |
| AEFS／IP-CAE 与项目的 gate-VAE | 首层权重组、固定预算下选中的列，或 $A_j\lvert g_j\rvert$ | 同一列预算的真实隐藏列预测质量，以及排名稳定性。IP-CAE 的固定 $k$ 子集直接在对应 $k$ 比较 |
| Law 的概率选列／Sparse VAE | 聚类相关概率，或观测列与潜因子的依赖 | 概率选列对应何种结构，是否退化到背景分布，解码载荷的汇总是否稳定 |
| Partial VAE／ACFlow 条件增益 | 给定同一隐藏目标时，加入该列带来的验证预测增益 | 用固定掩码和随机排名比较，观察高分列是否带来独立边际基线之外的改善 |
| 生成式预训练后做监督微调 | 用生成阶段初始化，再由当前任务标签更新 | 同标签量、同数据折的监督排序增益，生成阶段的分数冻结作对照 |

**这次 gate-VAE 给出了两个具体读数。** 原数据六折的 $Z$ 仍有 510–512 列非零，auto 给出的 $C$ 约为 $3.79\times10^{-10}$。潜变量 KL 接近零，负 ELBO 与独立标准高斯基线很接近。两种现象各有含义。前者表明这套 auto 校准没有把生成式模型推到有选择性的预算。后者表明这版编码器很少用潜变量传递行信息，单凭 ELBO 比较无法推断精确边际似然。文献中有针对后验塌缩的训练手段，改善潜变量使用仍无法从完全交换的 $X$ 推出由 $y$ 指定的那两列。[原数据 VAE 的结果](<记录 Records/研究记录 Research Record/2026-11-30 512维 VAE 特征选择.md>) · [后验塌缩研究][collapse]

**Ring/XOR 的限制来自数据本身。** 两个任务的 $X$ 在对应折可以逐项相同，生成器先抽出独立同分布的 512 列，再用指定两列计算标签。若换成另外一对列定义 $y$，$P(X)$ 仍然一样。均匀随机 Top-2 的期望 Recall@2 约为 $2/512=0.39\%$。因此固定原数据时，可以在无标签阶段报告生成指标和稳定性，把「是否帮助恢复标签真列」放到对齐标签量的微调实验评价。文献中处理缺失多标签的 Xu 等人，或用 $P(X)$ 构造对照列的 Model-X knockoffs，都保留了标签或响应参与选择，属于有标签或部分标签的另一类证据。[数据生成器](<../src/deep_regularization/feature_selection_data.py#L27>) · [Xu 等，AAAI 2020][missing-labels] · [Model-X][modelx]

还有一类论文用生成模型**生成特征索引序列**。例如 *Feature Selection as Deep Sequential Generative Learning* 的模型在「候选子集、下游预测效用」配对数据上训练，生成的是选择决策。我们这里的生成对象是观测数据 $X$ 或其隐藏列，这两类文献对应的训练目标不同。[Wang 等 §2–3][seq-selection]

## 阅读索引

| 价值 | 文献 | 阅读范围与采用理由 |
| --- | --- | --- |
| A+ | [Han 等，AEFS][aefs] | §2–4。用重构和首层列组正则直接选择原始输入，是项目 gate 方案的近邻 |
| A+ | [Doquet 与 Sebag，AgnoS][agnos] | §2.4–2.5，尤其算法 3。原文直接用可学习输入系数输出全列排名 |
| A+ | [Ma et al. EDDI. ICML 2019][eddi] | §3.2–3.3。条件生成与新增列价值的直接参考 |
| A+ | [Balin, Abid, Zou. Concrete Autoencoders. ICML 2019][cae] | §3–4。全局共享、选原始列的重构基线 |
| A+ | [Law 等，混合模型 feature saliency][law] | §3–5。概率生成时直接做原始列选择的线性／混合模型参照 |
| A | [Nilsson et al. Indirectly Parameterized Concrete Autoencoders. ICML 2024][ipcae] | §2、§4。重复选择和联合优化对照 |
| A | [Guan 等，全局与局部概率特征选择][guan] | §3–5。显式区分每个潜在簇的局部选择和全局选择 |
| A | [Li 等，ACFlow][acflow]、[Ivanov 等，VAEAC][vaeac] | 模型与实验。可比较两组 mask 下对同一输出的条件似然或预测质量 |
| A | [Moran 等，Sparse VAE][sparsevae] | §2–4。核对解码结构与可辨识假设 |
| A | [Shaham et al. Deep Unsupervised Feature Selection by Discarding Nuisance and Correlated Features. Neural Networks, 2022][lscae] | §4、§6.1。带可核验真值和相关干扰的实验 |
| A | [Chen, Bian, Qiao, Xie. Differentiable Gated Autoencoders for Unsupervised Feature Selection. Neurocomputing, 2024][dga] | 摘要及方法摘录。最接近共享门控结合重构，全文待核 |
| A− | [Atashgahi 等，QuickSelection][quickselection]、[Raftery 与 Dean][raftery] | 首层逐列权重评分，以及似然模型比较的两种对照 |
| A− | [Lindenbaum et al. Differentiable Unsupervised Feature Selection based on a Gated Laplacian. NeurIPS 2021][dufs] | §3–4。用门控更新样本图的非重构对照 |
| B+ | [Lifshitz et al. Unsupervised Feature Selection Through Group Discovery. AAAI 2026][groupfs] | 方法与实验部分。相关组和组覆盖的对照 |
| B+ | [Yoon et al. VIME. NeurIPS 2020][vime] | §4。掩码预测协议与后续低标签评价 |
| B+ | [Shi 等，TabDiff][tabdiff]、[He 等，后验塌缩][collapse] | 生成骨干备选，以及 KL 接近零的训练诊断 |
| B+ | [Petković 等，无标签全列排名][unsupervised-ranking] | §5–6。固定排名后对比多个 Top-$k$ 的评价协议 |
| B | [Xu 等，缺失标签的生成模型][missing-labels]、[Candès 等，Model-X][modelx] | 确认有标签或部分标签的生成式路线在何处使用响应 |
| B | [He, Cai, Niyogi. Laplacian Score for Feature Selection. NeurIPS 2005][ls] | 公式与算法。无需训练生成模型的逐列基线 |

分级按与项目问题的直接性及可用证据排列。2026-11-30 尝试 OpenAlex、Crossref 接口和题名索引检索，未取得一组可核对的同口径引用量。此处保留为未核验。文献中的实验证据均为原作者报告，项目 VAE 证据在对应的运行记录中。

## 参考文献

1. Ma, C., Tschiatschek, S., Palla, K., Hernández-Lobato, J. M., Nowozin, S., & Zhang, C. (2019). EDDI: Efficient Dynamic Discovery of High-Value Information with Partial VAE. ICML, PMLR 97, 4234–4243. [原文][eddi]
2. Balin, M. F., Abid, A., & Zou, J. (2019). Concrete Autoencoders: Differentiable Feature Selection and Reconstruction. ICML, PMLR 97, 444–453. [原文][cae]
3. Nilsson, A., Wijk, K., et al. (2024). Indirectly Parameterized Concrete Autoencoders. ICML, PMLR 235, 38237–38252. [原文][ipcae]
4. Shaham, U., Lindenbaum, O., Svirsky, J., & Kluger, Y. (2022). Deep unsupervised feature selection by discarding nuisance and correlated features. Neural Networks, 152, 34–43. [全文][lscae]
5. Chen, Z., Bian, J., Qiao, B., & Xie, X. (2024). Differentiable gated autoencoders for unsupervised feature selection. Neurocomputing, 601, 128202. [出版页][dga]
6. Lindenbaum, O., Shaham, U., et al. (2021). Differentiable Unsupervised Feature Selection based on a Gated Laplacian. NeurIPS 34. [原文][dufs]
7. Lifshitz, S., Lindenbaum, O., Mishne, G., Meir, R., & Benisty, H. (2026). Unsupervised Feature Selection Through Group Discovery. AAAI 40(28), 23496–23504. [原文][groupfs]
8. Yoon, J., Zhang, Y., Jordon, J., & van der Schaar, M. (2020). VIME: Extending the Success of Self- and Semi-supervised Learning to Tabular Domain. NeurIPS 33. [原文][vime]
9. He, X., Cai, D., & Niyogi, P. (2005). Laplacian Score for Feature Selection. NeurIPS 18. [原文][ls]
10. Han, K., Wang, Y., Zhang, C., Li, C., & Xu, C. (2018). Autoencoder Inspired Unsupervised Feature Selection. ICASSP, 2941–2945. [原文][aefs]
11. Atashgahi, Z., Sokar, G., et al. (2022). Quick and robust feature selection: the strength of energy-efficient sparse training for autoencoders. Machine Learning 111, 377–414. [原文][quickselection]
12. Law, M. H. C., Figueiredo, M. A. T., & Jain, A. K. (2004). Simultaneous Feature Selection and Clustering Using Mixture Models. IEEE TPAMI 26(9), 1154–1166. [原文][law]
13. Guan, Y., Dy, J. G., & Jordan, M. I. (2011). A Unified Probabilistic Model for Global and Local Unsupervised Feature Selection. ICML. [原文][guan]
14. Raftery, A. E., & Dean, N. (2006). Variable Selection for Model-Based Clustering. JASA 101(473), 168–178. [原文][raftery]
15. Moran, G. E., Sridhar, D., Wang, Y., & Blei, D. M. (2022). Identifiable Deep Generative Models via Sparse Decoding. TMLR. [原文][sparsevae]
16. Ivanov, O., Figurnov, M., & Vetrov, D. (2019). Variational Autoencoder with Arbitrary Conditioning. ICLR. [原文][vaeac]
17. Li, Y., Akbar, S., & Oliva, J. (2020). ACFlow: Flow Models for Arbitrary Conditional Likelihoods. ICML, PMLR 119, 5831–5841. [原文][acflow]
18. Shi, J., Xu, M., Hua, H., Zhang, H., Ermon, S., & Leskovec, J. (2025). TabDiff: a Mixed-type Diffusion Model for Tabular Data Generation. ICLR. [原文][tabdiff]
19. He, J., Spokoyny, D., Neubig, G., & Berg-Kirkpatrick, T. (2019). Lagging Inference Networks and Posterior Collapse in Variational Autoencoders. ICLR. [原文][collapse]
20. Xu, Y., Wang, J., & Wei, J. (2020). To Avoid the Pitfall of Missing Labels in Feature Selection: A Generative Model Gives the Answer. AAAI. [原文][missing-labels]
21. Candès, E., Fan, Y., Janson, L., & Lv, J. (2018). Panning for Gold: ‘Model-X’ Knockoffs for High Dimensional Controlled Variable Selection. JRSS B 80(3), 551–577. [原文][modelx]
22. Wang, D., Chen, H., et al. (2024). Feature Selection as Deep Sequential Generative Learning. arXiv:2403.03838. [所读版本][seq-selection]
23. Doquet, G., & Sebag, M. (2019). Agnostic Feature Selection. ECML PKDD. [原文][agnos]
24. Petković, M., Kocev, D., Škrlj, B., & Džeroski, S. (2021). Ensemble- and distance-based feature ranking for unsupervised learning. International Journal of Intelligent Systems 36(7), 3068–3086. [原文][unsupervised-ranking]

[cae]: https://proceedings.mlr.press/v97/balin19a.html
[cae-pdf]: https://proceedings.mlr.press/v97/balin19a/balin19a.pdf
[ipcae]: https://proceedings.mlr.press/v235/nilsson24b.html
[ipcae-pdf]: https://raw.githubusercontent.com/mlresearch/v235/main/assets/nilsson24b/nilsson24b.pdf
[dga]: https://doi.org/10.1016/j.neucom.2024.128202
[ls]: https://proceedings.neurips.cc/paper/2005/file/b5b03f06271f8917685d14cea7c6c50a-Paper.pdf
[dufs]: https://proceedings.nips.cc/paper/2021/hash/0bc10d8a74dbafbf242e30433e83aa56-Abstract.html
[dufs-pdf]: https://papers.nips.cc/paper_files/paper/2021/file/0bc10d8a74dbafbf242e30433e83aa56-Paper.pdf
[lscae]: https://pmc.ncbi.nlm.nih.gov/articles/PMC9526895/
[groupfs]: https://ojs.aaai.org/index.php/AAAI/article/download/39521/43482
[vime]: https://proceedings.neurips.cc/paper_files/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html
[vime-pdf]: https://proceedings.neurips.cc/paper_files/paper/2020/file/7d97667a3e056acab9aaf653807b4a03-Paper.pdf
[eddi]: https://proceedings.mlr.press/v97/ma19c.html
[eddi-pdf]: https://proceedings.mlr.press/v97/ma19c/ma19c.pdf
[eddi-code]: https://github.com/microsoft/EDDI
[aefs]: https://hebingsheng.github.io/data/2018%20ICASSP%20Feature%20Selector.pdf
[quickselection]: https://link.springer.com/article/10.1007/s10994-021-06063-x
[law]: https://www.lx.it.pt/~mtf/IEEE_TPAMI_2004_Law_Figueiredo_Jain.pdf
[guan]: https://people.eecs.berkeley.edu/~jordan/papers/guan-dy-jordan-icml11.pdf
[raftery]: https://sites.stat.washington.edu/courses/stat527/s14/readings/RafteryDean_JASA_2006.pdf
[sparsevae]: https://www.cs.columbia.edu/~blei/papers/MoranSridharWangBlei2022.pdf
[vaeac]: https://openreview.net/pdf/b75cbdbbfb76d5186efeafede5a7ae333c7cc456.pdf
[acflow]: https://proceedings.mlr.press/v119/li20a.html
[acflow-pdf]: https://proceedings.mlr.press/v119/li20a/li20a.pdf
[tabdiff]: https://proceedings.iclr.cc/paper_files/paper/2025/hash/5c882988ce5fac487974ee4f415b96a9-Abstract-Conference.html
[tabdiff-pdf]: https://openreview.net/pdf?id=swvURjrt8z
[collapse]: https://openreview.net/pdf/47f79f4015dbabc7f2eab6e432cddf975cf1c486.pdf
[missing-labels]: https://ojs.aaai.org/index.php/AAAI/article/download/6127/5983
[modelx]: https://academic.oup.com/jrsssb/article/80/3/551/7048447
[seq-selection]: https://arxiv.org/html/2403.03838
[agnos]: https://www.ecmlpkdd2019.org/downloads/paper/744.pdf
[unsupervised-ranking]: https://onlinelibrary.wiley.com/doi/10.1002/int.22390
