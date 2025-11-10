import seaborn as sns
import matplotlib.pyplot as plt

# 输入数据
x = [10, 20, 30, 40, 50]
y1 = [421.2, 691.4, 942.0, 1287, 1701]
y2 = [422.6, 690, 951, 1290, 1721]
y3 = [421.2, 689, 948, 1271, 1731]
y4 = [431, 641, 931, 1157, 1667]
y5 = [531, 892, 1341,1741, 2132]
color1 = "#038355" # 孔雀绿
color2 = "#ffc34e" # 向日黄
color3 = "#FFC0CB"
color4 = "#0000CD"
color5 = "#FF8C00"
font = {'family' : 'Times New Roman',
        'size'   : 12}
plt.rc('font', **font)

# 绘图
sns.set_style("whitegrid") # 设置背景样式
sns.lineplot(x=x, y=y1, color=color1, linewidth=2.0, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label='sRABPRE')
sns.lineplot(x=x, y=y2, color=color2, linewidth=2.0, marker="s", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label='RABPRE')
# sns.lineplot(x=x, y=y3, color=color3, linewidth=2.0, marker="x", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label='RABE')
sns.lineplot(x=x, y=y4, color=color4, linewidth=2.0, marker="^", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label='ABPRE')
sns.lineplot(x=x, y=y5, color=color5, linewidth=2.0, marker="D", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label='MA-ABPRE')

# 添加标题和标签
plt.title("", fontweight='bold', fontsize=14)
plt.xlabel("Number of attributes", fontsize=12)
plt.ylabel("computational cost(ms)", fontsize=12)

# 添加图例
plt.legend(loc='upper left', frameon=True, fontsize=10)

# 设置刻度字体和范围
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.xlim(10, 50)
plt.ylim(0, 4000)

# 设置坐标轴样式
for spine in plt.gca().spines.values():
    spine.set_edgecolor("#CCCCCC")
    spine.set_linewidth(1.5)

plt.savefig('lineplot.png', dpi=300, bbox_inches='tight')
# 显示图像
plt.show()