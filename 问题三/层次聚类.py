import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage,dendrogram,fcluster
from sklearn.preprocessing import StandardScaler

#设置中文显示
plt.rcParams["font.family"]=["SimHei","Microsoft YaHei","Heiti TC"]
plt.rcParams["axes.unicode_minus"]=False

df=pd.read_excel(r"D:\Desktop\数学建模\2025C\附件（男胎_3）.xlsx")
bmi_data=df[['孕妇BMI']].dropna()

scaler=StandardScaler()
bmi_scaled=scaler.fit_transform(bmi_data)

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
    truncate_mode='lastp',
    p=30
)
plt.title('BMI层次聚类树状图')
plt.xlabel('样本索引（简化显示）')
plt.ylabel('距离')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#设定聚类数k并分组
k=3
bmi_data['聚类标签']=fcluster(linked,t=k,criterion='maxclust')

#计算每组BMI区间（按最小值排序）
cluster_stats=bmi_data.groupby('聚类标签')['孕妇BMI'].agg(['min','max']).sort_values('min')

cluster_stats['区间']=cluster_stats.apply(lambda row:f"[{row['min']:.1f},{row['max']:.1f}]",axis=1)

#按BMI区间最小值排序并重新编号
sorted_bmi=cluster_stats.sort_values('min').reset_index(drop=True)
sorted_bmi.index=range(1,len(sorted_bmi)+1)#重新编号为1、2、3
sorted_bmi.index.name='聚类标签'#恢复索引名称

print("按BMI从低到高排序的分组结果：")
print(sorted_bmi[['区间']])

#离群值检测与箱线图绘制
plt.figure(figsize=(12,7))

#创建映射关系
label_mapping={old_label:new_label for new_label,old_label in enumerate(cluster_stats.index,1)}
bmi_data['新聚类标签']=bmi_data['聚类标签'].map(label_mapping)

box_data=[bmi_data[bmi_data['新聚类标签']==i]['孕妇BMI'] for i in range(1,k+1)]
#计算每组的离群值
outliers=[]
outlier_counts=[]

for i in range(1,k+1):
    data=bmi_data[bmi_data['新聚类标签']==i]['孕妇BMI']
    q1=data.quantile(0.25)
    q3=data.quantile(0.75)
    iqr=q3-q1
    low_bound=q1-1.5*iqr
    up_bound=q3+1.5*iqr

    #检测离群值
    group_outliers=data[(data<low_bound)|(data>up_bound)]
    outliers.append(group_outliers)
    outlier_counts.append(f"离群值:{len(group_outliers)}个")

    print(f"\n第{i}组离群值检测:")
    print(f"四分位范围(IQR):{iqr:.2f}")
    print(f"正常范围:[{low_bound:.2f},{up_bound:.2f}]")
    print(f"离群值数量:{len(group_outliers)}个")
    if len(group_outliers)>0:
        print(f"离群值:{','.join([f'{x:.2f}'for x in group_outliers])}")

#绘制箱线图
box=plt.boxplot(box_data,patch_artist=True,widths=0.6,showfliers=True)

colors=['#FF9999','#66B2FF','#99FF99']
for patch,color in zip(box['boxes'],colors):
    patch.set_facecolor(color)

plt.title('各BMI聚类组的分布箱线图（含离群值检测）',fontsize=14)
plt.xlabel('聚类标签',fontsize=12)
plt.ylabel('孕妇BMI值',fontsize=12)
plt.xticks(range(1,k+1),[f'组{i}'for i in range(1,k+1)])

for i in range(1,k+1):
    interval=sorted_bmi.loc[i,'区间']
    plt.text(i,plt.ylim()[1]*0.95,f'区间:{interval}',
             ha='center',va='top',fontsize=10)
    plt.text(i,plt.ylim()[1]*0.90,outlier_counts[i-1],
             ha='center',va='top',fontsize=10,color='red')

plt.grid(axis='y',linestyle='--',alpha=0.7)
plt.tight_layout()
plt.show()