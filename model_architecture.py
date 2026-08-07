# ==============================================================================
# 项目名称：针灸干预线粒体能量代谢的生物信息学分析流水线 (V3 顶配版)
# 核心新增：全局火山图 (Volcano Plot) 与 基因集富集分析 (GSEA)
# ==============================================================================

suppressMessages(library(clusterProfiler))
suppressMessages(library(org.Rn.eg.db)) # 大鼠数据库
suppressMessages(library(enrichplot))
suppressMessages(library(ggplot2))

# 1. 真实数据读取与全局预处理 --------------------------------------------------
print("模块 1：加载全转录组表达数据...")

# 【实战替换点】：读取包含所有测序基因的完整结果表格
# my_data <- read.csv("data/acupuncture_all_genes.csv", stringsAsFactors = FALSE)

# [模拟数据生成]：为了画火山图和GSEA，我们需要成百上千个包含显著与不显著的基因
set.seed(42)
mock_genes <- as.character(sample(10000:30000, 800))
mock_lfc <- rnorm(800, mean = 0, sd = 1.2)
mock_pval <- runif(800, min = 0, max = 1)
# 人为制造一些显著的代谢相关差异基因
mock_pval[abs(mock_lfc) > 1.5] <- runif(sum(abs(mock_lfc) > 1.5), 0, 0.04)

full_data <- data.frame(
  Entrez_ID = mock_genes,
  log2FoldChange = mock_lfc,
  pvalue = mock_pval
)

# 标记上下调状态 (阈值：|Log2FC| > 1 且 P < 0.05)
full_data$Significance <- "Not Sig"
full_data$Significance[full_data$log2FoldChange > 1 & full_data$pvalue < 0.05] <- "Up-regulated"
full_data$Significance[full_data$log2FoldChange < -1 & full_data$pvalue < 0.05] <- "Down-regulated"


# 2. 绘制全局火山图 (Volcano Plot) ---------------------------------------------
print("模块 2：绘制基因表达火山图...")

p_volcano <- ggplot(full_data, aes(x = log2FoldChange, y = -log10(pvalue), color = Significance)) +
  geom_point(alpha = 0.7, size = 1.5) +
  scale_color_manual(values = c("Up-regulated" = "#d73027", 
                                "Down-regulated" = "#4575b4", 
                                "Not Sig" = "grey80")) +
  geom_vline(xintercept = c(-1, 1), linetype = "dashed", color = "black") +
  geom_hline(yintercept = -log10(0.05), linetype = "dashed", color = "black") +
  theme_minimal() +
  labs(title = "Volcano Plot: Acupuncture vs Model", 
       x = "Log2 Fold Change", y = "-Log10(P-value)")

print(p_volcano)


# 3. 数据准备：提取用于 GO/KEGG 的显著基因 & 用于 GSEA 的全排序基因 ------------
# 提取显著差异基因 (用于传统的 GO/KEGG)
sig_genes <- full_data$Entrez_ID[full_data$Significance != "Not Sig"]

# 提取并构建 GSEA 需要的 Ranked Gene List (按 Log2FC 从大到小排序的数值型向量)
gsea_list <- full_data$log2FoldChange
names(gsea_list) <- full_data$Entrez_ID
gsea_list <- sort(gsea_list, decreasing = TRUE)


# 4. 基因集富集分析 (GSEA) ----------------------------------------------------
print("模块 3：运行 GSEA (无需人为设定阈值)...")

# 运行 GO 数据库的 GSEA 分析
gse_go <- gseGO(geneList     = gsea_list,
                OrgDb        = org.Rn.eg.db,
                ont          = "BP",
                minGSSize    = 10,
                pvalueCutoff = 0.05,
                verbose      = FALSE)

# 绘制 GSEA 标志性的跑道图 (Ridgeplot / GSEAplot)
# 注意：模拟数据可能因过于随机而跑不出显著通路，实际数据取消下方注释即可出图
# if (nrow(gse_go) > 0) {
#   p_gsea <- gseaplot2(gse_go, geneSetID = 1, title = gse_go$Description[1])
#   print(p_gsea)
# }


# 5. 传统 GO 分析与网络图 (保留上一版精华) -------------------------------------
print("模块 4：运行常规 GO 并绘制网络图...")
if(length(sig_genes) > 0) {
  ego_bp <- enrichGO(gene = sig_genes, OrgDb = org.Rn.eg.db, ont = "BP", pvalueCutoff = 0.05, readable = TRUE)
  sig_lfc <- full_data$log2FoldChange[full_data$Significance != "Not Sig"]
  names(sig_lfc) <- sig_genes
  
  # p_cnet <- cnetplot(ego_bp, foldChange=sig_lfc, circular=TRUE, colorEdge=TRUE)
}

print("✅ V3 全流水线 (Volcano + GSEA + GO) 运行完毕！")
