# 论文对齐说明（AI生成）

## 论文原文关键点

1. Compound decoder 是 GPT-like chemical language model，先在 10M PubChem SMILES 上做 next-token 预训练。
2. Protein encoder 是 Transformer，并使用 distance-aware attention 编码 pocket 的序列与几何信息。
3. Contextual encoder 是 VAE encoder，输入 pocket + ligand，建模 q(z|x,y)。
4. 微调目标为 reconstruction + beta * KL。
5. Design 阶段只给 protein；Refine 阶段给 protein + seed compound。

## 本工程如何落地

### 1. Processing 3D input
- pocket 的 amino acid type 走 embedding
- 3D centroid 坐标做线性映射
- 先中心化，再做随机 roto-translation augmentation

### 2. Protein encoder
- 使用多层 attention block
- attention logits 中加入基于残基距离的 bias
- 可通过 ablation 关闭 distance-aware attention

### 3. Contextual encoder
- 输入 pocket token 与 ligand token 的拼接序列
- 输出 mu/logvar
- 训练时使用 reparameterization trick

### 4. Compound decoder
- 自回归 causal decoding
- fine-tune 时通过 cross-attention 读取 protein context

### 5. 训练目标
- decoder CE loss
- KL loss
- 可选 auxiliary logging

## 有意保留的现实差异

这套工程尽量对齐论文 Methods，但以下方面仍然需要你自己用真实资源扩展：

- 10M PubChem 的真实大规模训练时长
- CrossDocked 与 PDB 的真实完整数据清洗
- docking、Ligandformer、商业库检索、湿实验
- 论文表格数值的逐项重现

也就是说：

- **方法结构：对齐**
- **工程链路：完整**
- **论文最终数值：不承诺天然复现**
