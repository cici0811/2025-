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

def plot_survival_curves(df):
    #绘制生存曲线
    kmf=KaplanMeierFitter()
    groups=df['bmi_group'].dropna().unique()

    def get_sort_key(group):
        start=float(group.split(',')[0].strip('['))
        return start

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
    plt.grid(alpha=0.3)
    plt.show()

 #对不同BMI分组进行Log-Rank检验
def logrank_test_bmi_groups(df):

    groups=df['bmi_group'].dropna().unique()

    def get_sort_key(group):
        start=float(group.split(',')[0].strip('['))
        return start

    groups=sorted(groups,key=get_sort_key)
    num_groups=len(groups)
    p_values=np.zeros((num_groups,num_groups))

    for i in range(num_groups):
        for j in range(i+1,num_groups):
            group1=df[df['bmi_group']==groups[i]]
            group2=df[df['bmi_group']==groups[j]]
            weeks1=(group1['检测孕周（天数）']/7).round(1)
            weeks2=(group2['检测孕周（天数）']/7).round(1)
            result=logrank_test(weeks1,weeks2,
                              event_observed_A=group1['Y染色体浓度是否达标'],
                              event_observed_B=group2['Y染色体浓度是否达标'])
            p_values[i,j]=result.p_value
            p_values[j,i]=result.p_value

    p_values_df=pd.DataFrame(p_values,index=groups,columns=groups)
    print("不同BMI分组间的Log-Rank检验p值：")
    print(p_values_df)

    #绘制热力图
    plt.figure(figsize=(10,8))
    sns.heatmap(p_values_df,annot=p_values_df.applymap(lambda x:f"{x:.3f}"),fmt="",cmap='Reds',vmin=0,vmax=1)
    plt.title('不同BMI分组间Log-Rank检验p值热力图',fontsize=14)
    plt.show()

def cox_regression_by_bmi_groups(df):
    #对每个BMI分组单独进行Cox回归分析
    groups=df['bmi_group'].dropna().unique()

    def get_sort_key(group):
        start=float(group.split(',')[0].strip('['))
        return start

    groups=sorted(groups,key=get_sort_key)

    results={}
    all_vars=['孕妇BMI','年龄','身高','体重']

    for group in groups:
        subset=df[df['bmi_group']==group].copy()
        cph_data=subset[['检测孕周（天数）','Y染色体浓度是否达标']+all_vars].dropna()
        cph_data['检测孕周（周数）']=(cph_data['检测孕周（天数）']/7).round(1)

        if len(cph_data)<10:
            print(f"\nBMI分组{group}样本量不足（{len(cph_data)}），跳过该组Cox分析。")
            continue

        cph=CoxPHFitter()
        cph.fit(cph_data,duration_col='检测孕周（周数）',event_col='Y染色体浓度是否达标')
        print(f"\nBMI分组{group}的Cox回归分析结果:")
        cph.print_summary()

        #绘制风险比图
        summary=cph.summary.loc[all_vars]
        hr=summary['exp(coef)']
        ci_lower=summary['exp(coef)lower95%']
        ci_upper=summary['exp(coef)upper95%']

        plt.figure(figsize=(10,6))
        y_pos=np.arange(len(all_vars))
        plt.errorbar(hr,y_pos,xerr=[hr-ci_lower,ci_upper-hr],
                     fmt='o',color='#FF4B4B',ecolor='gray',elinewidth=2,capsize=4)

        plt.yticks(y_pos,all_vars)
        plt.axvline(1,color='black',linestyle='--')
        plt.xlabel('风险比(HR)')
        plt.title(f'BMI组{group}各因素的风险比',fontsize=14)
        plt.grid(alpha=0.3)
        plt.show()

        results[group]=cph

    return results

file_path=r"D:\Desktop\数学建模\2025C\附件（男胎）.xlsx"
data=load_data(file_path)

data['Y染色体浓度是否达标']=data['Y染色体浓度']>=0.04
data=bmi_grouping(data)

#绘制生存曲线
plot_survival_curves(data)

#对不同BMI分组进行Log-Rank检验
logrank_test_bmi_groups(data)

#分组Cox回归分析
cox_results=cox_regression_by_bmi_groups(data)