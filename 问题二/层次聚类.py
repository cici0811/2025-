import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage,dendrogram,fcluster
from sklearn.preprocessing import StandardScaler

#设置中文显示
plt.rcParams["font.family"]=["SimHei","Microsoft YaHei","Heiti TC"]
plt.rcParams["axes.unicode_minus"]=False

df=pd.read_excel(r"D:\Desktop\数学建模\2025C\附件（男胎）.xlsx")
bmi_data=df[['孕妇BMI']].dropna()
scaler=StandardScaler()
bmi_scaled=scaler.fit_transform(bmi_data)

#层次聚类
linked=linkage(bmi_scaled,method='ward')

#绘制树状图
plt.figure(figsize=(10,6))
dendrogram(
    linked,
    orientation='top',
    distance_sort='descending',
    show_leaf_counts=True,
    leaf_rotation=0,
    leaf_font_size=6,
    truncate_mode='lastp',#截断模式，只显示最后p个合并
    p=30
)
plt.title('BMI层次聚类树状图')
plt.xlabel('样本索引（简化显示）')
plt.ylabel('距离')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#设定聚类数k并分组
k=4
bmi_data['聚类标签']=fcluster(linked,t=k,criterion='maxclust')

#计算每组BMI区间
cluster_stats=bmi_data.groupby('聚类标签')['孕妇BMI'].agg(['min','max']).sort_values('min')
cluster_stats['区间']=cluster_stats.apply(lambda row:f"[{row['min']:.1f},{row['max']:.1f}]",axis=1)

#按BMI区间最小值排序并重新编号
sorted_by_bmi=cluster_stats.sort_values('min').reset_index(drop=True)
sorted_by_bmi.index=range(1,len(sorted_by_bmi)+1)
sorted_by_bmi.index.name='聚类标签'

print("按BMI从低到高排序的分组结果：")
print(sorted_by_bmi[['区间']])

#绘制箱线图
plt.figure(figsize=(10,6))

label_mapping={old_label:new_label for new_label,old_label in enumerate(cluster_stats.index,1)}
bmi_data['新聚类标签']=bmi_data['聚类标签'].map(label_mapping)

box_data=[bmi_data[bmi_data['新聚类标签']==i]['孕妇BMI'] for i in range(1,k+1)]
box=plt.boxplot(box_data,patch_artist=True,widths=0.6)

colors=['#FF9999','#66B2FF','#99FF99','#FFCC99']
for patch,color in zip(box['boxes'],colors):
    patch.set_facecolor(color)

plt.title('各BMI聚类组的分布箱线图',fontsize=14)
plt.xlabel('聚类标签',fontsize=12)
plt.ylabel('孕妇BMI值',fontsize=12)
plt.xticks(range(1,k+1),[f'组{i}'for i in range(1,k+1)])

for i in range(1,k+1):
    interval=sorted_by_bmi.loc[i,'区间']
    plt.text(i,plt.ylim()[1]*0.95,f'区间:{interval}',
             ha='center',va='top',fontsize=10)

plt.grid(axis='y',linestyle='--',alpha=0.7)
plt.tight_layout()
plt.show()