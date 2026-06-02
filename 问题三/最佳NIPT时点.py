import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter,CoxPHFitter
from lifelines.statistics import logrank_test
import seaborn as sns

#设置中文字体
plt.rcParams["font.family"]=["SimHei","Microsoft YaHei","Heiti TC"]
plt.rcParams["axes.unicode_minus"]=False

def load_data(file_path):
    return pd.read_excel(file_path)

def bmi_grouping(df):
    bins=[20.7,31.9,35.3,46.9]
    labels=['[20.7,31.9)','[31.9,35.3)','[35.3,46.9)']
    df['bmi_group']=pd.cut(df['孕妇BMI'],bins=bins,labels=labels,include_lowest=True)
    return df

    #绘制生存曲线
def plot_survival_curves(df):
    kmf=KaplanMeierFitter()
    groups=df['bmi_group'].dropna().unique()

    def get_sort_key(group):
        if group.startswith('<'):
            return float('-inf')
        elif group.startswith('>'):
            return float('inf')
        else:
            start_str=group.split(',')[0].strip('[')
            return float(start_str)

    groups=sorted(groups,key=get_sort_key)

    plt.figure(figsize=(10,6))

    for group in groups:
        subset=df[df['bmi_group']==group]
        weeks=(subset['检测孕周（天数）']/7).round(1)
        kmf.fit(weeks,subset['Y染色体浓度是否达标'],label=group)
        kmf.plot(ax=plt.gca())

    plt.title('不同BMI分组的胎儿Y染色体浓度达标生存曲线')
    plt.xlabel('孕周')
    plt.xticks(rotation=45)
    plt.ylabel('生存概率（未达标概率）')
    plt.legend(title='bmi_group')
    plt.grid(True)
    plt.show()

#对不同BMI分组进行Log-Rank检验
def logrank_test_bmi_groups(df):
    groups=df['bmi_group'].dropna().unique()

    def get_sort_key(group):
        if group.startswith('<'):
            return float('-inf')
        elif group.startswith('>'):
            return float('inf')
        else:
            start_str=group.split(',')[0].strip('[')
            return float(start_str)

    groups=sorted(groups,key=get_sort_key)

    num_groups=len(groups)
    p_values=np.zeros((num_groups,num_groups))

    for i in range(num_groups):
        for j in range(i+1,num_groups):
            group1=df[df['bmi_group']==groups[i]]
            group2=df[df['bmi_group']==groups[j]]
            weeks1=(group1['检测孕周（天数）']/7).round(1)
            weeks2=(group2['检测孕周（天数）']/7).round(1)
            result=logrank_test(weeks1,weeks2,event_observed_A=group1['Y染色体浓度是否达标'],
                              event_observed_B=group2['Y染色体浓度是否达标'])
            p_values[i,j]=result.p_value
            p_values[j,i]=result.p_value

    p_values_df=pd.DataFrame(p_values,index=groups,columns=groups)
    print("不同BMI分组间的Log-Rank检验p值：")
    print(p_values_df)

    #绘制热力图
    plt.figure(figsize=(8,6))
    sns.heatmap(p_values_df,annot=True,cmap='Reds',vmin=0,vmax=1)
    plt.title('不同BMI分组间Log-Rank检验p值热力图')
    plt.show()

#对单个分组进行Cox比例风险模型分析影响因素
def cox_regression_analysis_for_group(subset):
    cph_data=subset[['检测孕周（天数）','Y染色体浓度是否达标','孕妇BMI','年龄','身高','体重']].dropna()
    cph_data['检测孕周（周数）']=(cph_data['检测孕周（天数）']/7).round(1)
    cph=CoxPHFitter()
    cph.fit(cph_data,duration_col='检测孕周（周数）',event_col='Y染色体浓度是否达标')
    return cph

#最佳NIPT时点预测
def find_optimal_nipt_time_for_group(cph,subset,acceptable_non达标_rate):
    covariate_columns=['检测孕周（天数）','孕妇BMI','年龄','身高','体重']
    covariate_data=subset[covariate_columns].dropna()

    #计算该分组各协变量的中位数
    median_values=covariate_data.median().to_dict()

    #创建一个具有该分组中位数特征的新数据点
    new_data_point=pd.DataFrame([median_values])
    new_data_point['检测孕周（周数）']=(new_data_point['检测孕周（天数）']/7).round(1)

    #预测生存曲线
    survival_curve=cph.predict_survival_function(new_data_point)

    #找到生存概率低于可接受未达标率的第一个时间点
    optimal_time=None
    for time,survival_prob in survival_curve.iloc[:,0].items():
        if 1-survival_prob>=acceptable_non达标_rate:
            optimal_time=time
            break

    return optimal_time

file_path='D:/Desktop/数学建模/2025C/附件（男胎）.xlsx'
data=load_data(file_path)

data['Y染色体浓度是否达标']=data['Y染色体浓度']>=0.04

data=bmi_grouping(data)

#绘制生存曲线
plot_survival_curves(data)

#对不同BMI分组进行Log-Rank检验
logrank_test_bmi_groups(data)

#假设可接受的未达标率为0.1
acceptable_non达标_rate=0.1

groups=data['bmi_group'].dropna().unique()
for group in groups:
    subset=data[data['bmi_group']==group]
    cph_model=cox_regression_analysis_for_group(subset)
    optimal_nipt_time=find_optimal_nipt_time_for_group(cph_model,subset,acceptable_non达标_rate)

    if optimal_nipt_time is not None:
        print(f"BMI分组{group}的最佳NIPT时点为孕周:{optimal_nipt_time}")
    else:
        print(f"BMI分组{group}在当前设定下未找到满足条件的最佳NIPT时点")