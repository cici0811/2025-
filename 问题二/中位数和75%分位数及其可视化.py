import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

#设置中文字体
plt.rcParams["font.family"]=["SimHei","Microsoft YaHei","Heiti TC"]
plt.rcParams["axes.unicode_minus"]=False

df=pd.read_excel(r"D:\Desktop\数学建模\2025C\附件（男胎）.xlsx")

#简单经验分组方式
bins1=[18.5,24,28,32,float('inf')]
labels1=['(18.5,24)','(24,28)','(28,32)','(>32)']
df['bmi_group1']=pd.cut(df['孕妇BMI'],bins=bins1,labels=labels1,right=False)

#分层聚类分组方式
bins2=[20.7,31.1,33.0,37.8,45.7]
labels2=['(20.7,31.1)','(31.1,33.0)','(33.0,37.8)','(37.8,45.7)']
df['bmi_group2']=pd.cut(df['孕妇BMI'],bins=bins2,labels=labels2,right=False)

#计算简单经验分组方式下每组的孕周天数中位数
grouped1_median=df.groupby('bmi_group1')['检测孕周（天数）'].median()
#计算简单经验分组方式下每组的孕周天数75%分位数
grouped1_75quantile=df.groupby('bmi_group1')['检测孕周（天数）'].quantile(0.75)

#计算分层聚类分组方式下每组的孕周天数中位数
grouped2_median=df.groupby('bmi_group2')['检测孕周（天数）'].median()
#计算分层聚类分组方式下每组的孕周天数75%分位数
grouped2_75quantile=df.groupby('bmi_group2')['检测孕周（天数）'].quantile(0.75)

print("简单经验分组方式下每组的孕周天数中位数：")
print(grouped1_median)
print("简单经验分组方式下每组的孕周天数75%分位数：")
print(grouped1_75quantile)
print("\n分层聚类分组方式下每组的孕周天数中位数：")
print(grouped2_median)
print("分层聚类分组方式下每组的孕周天数75%分位数：")
print(grouped2_75quantile)

y_min=0
y_max=180

#绘制简单经验分组方式的中位数和75%分位数图
plt.figure(figsize=(8,6))
x_pos1=range(len(grouped1_median))
bar_width=0.25
bars_median=plt.bar(x_pos1,grouped1_median,width=bar_width,label='中位数',color='skyblue')
bars_75quantile=plt.bar([pos+bar_width for pos in x_pos1],grouped1_75quantile,width=bar_width,label='75%分位数',color='orange')

for bar in bars_median:
    height=bar.get_height()
    plt.text(bar.get_x()+bar.get_width()/2,height,f'{height:.1f}',ha='center',va='bottom',fontsize=12)

for bar in bars_75quantile:
    height=bar.get_height()
    plt.text(bar.get_x()+bar.get_width()/2,height,f'{height:.1f}',ha='center',va='bottom',fontsize=12)

plt.xticks([pos+bar_width/2 for pos in x_pos1],grouped1_median.index,fontsize=12,rotation=0)
plt.title('简单经验分组方式下孕周天数中位数和75%分位数',fontsize=14)
plt.xlabel('BMI分组区间',fontsize=14)
plt.ylabel('孕周天数',fontsize=14)
plt.ylim(y_min,y_max)
plt.legend()
plt.tight_layout()
plt.show()

#绘制分层聚类分组方式的中位数和75%分位数图
plt.figure(figsize=(8,6))
x_pos2=range(len(grouped2_median))
bars_median=plt.bar(x_pos2,grouped2_median,width=bar_width,label='中位数',color='skyblue')
bars_75quantile=plt.bar([pos+bar_width for pos in x_pos2],grouped2_75quantile,width=bar_width,label='75%分位数',color='orange')

for bar in bars_median:
    height=bar.get_height()
    plt.text(bar.get_x()+bar.get_width()/2,height,f'{height:.1f}',ha='center',va='bottom',fontsize=12)

for bar in bars_75quantile:
    height=bar.get_height()
    plt.text(bar.get_x()+bar.get_width()/2,height,f'{height:.1f}',ha='center',va='bottom',fontsize=12)

plt.xticks([pos+bar_width/2 for pos in x_pos2],grouped2_median.index,fontsize=12,rotation=0)
plt.title('分层聚类分组方式下孕周天数中位数和75%分位数',fontsize=14)
plt.xlabel('BMI分组区间',fontsize=14)
plt.ylabel('孕周天数',fontsize=14)
plt.ylim(y_min,y_max)
plt.legend()
plt.tight_layout()
plt.show()