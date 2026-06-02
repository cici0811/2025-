import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts

#设置中文字体
plt.rcParams["font.family"]=["SimHei","Microsoft YaHei","Heiti TC"]
plt.rcParams["axes.unicode_minus"]=False

def load_data(file_path):
    return pd.read_excel(file_path)

def bmi_grouping(df,bins,labels):
    df['bmi_group']=pd.cut(df['孕妇BMI'],bins=bins,labels=labels)
    return df

#绘制生存曲线
def plot_survival_curves(df,group_column,title):
    kmf=KaplanMeierFitter()
    groups=df[group_column].dropna().unique()

    #提取区间起始值
    def get_start(group):
        if group.startswith('<'):
            return float('-inf')
        elif group.startswith('>'):
            return float('inf')
        else:
            start_str=group.split(',')[0].strip('[')
            return float(start_str)

    #对分组进行排序
    groups=sorted(groups,key=get_start)
    plt.figure(figsize=(10,6))

    for group in groups:
        subset=df[df[group_column]==group]
        #将检测"孕周（天数）"转换为周数
        weeks=subset['检测孕周（天数）']/7
        kmf.fit(weeks,subset['Y染色体浓度是否达标'],label=group)
        kmf.plot(ax=plt.gca())

    plt.title(title,fontsize=14)
    plt.xlabel('孕周',fontsize=14)
    plt.ylabel('生存概率（未达标概率）',fontsize=14)
    plt.legend(title=group_column,fontsize=12)
    plt.grid(True)
    add_at_risk_counts(kmf,ax=plt.gca())
    plt.show()

file_path=r"D:\Desktop\数学建模\2025C\附件（男胎）.xlsx"
data=load_data(file_path)

data['Y染色体浓度是否达标']=data['Y染色体浓度']>=0.04

cluster_bins=[20.7,31.9,35.3,46.9]
cluster_labels=['[20.7,31.9)','[31.9,35.3)','[35.3,46.9)']
cluster_data=bmi_grouping(data.copy(),cluster_bins,cluster_labels)

#简单经验分组
experience_bins=[18.5,24,28,32,float('inf')]
experience_labels=['[18.5,24)','[24,28)','[28,32)','>32']
experience_data=bmi_grouping(data.copy(),experience_bins,experience_labels)

#绘制分层聚类分组方式的生存曲线
plot_survival_curves(cluster_data,'bmi_group','分层聚类分组方式的Kaplan-Meier曲线')

#绘制简单经验分组方式的生存曲线
plot_survival_curves(experience_data,'bmi_group','简单经验分组方式的Kaplan-Meier曲线')