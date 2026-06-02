import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter,CoxPHFitter
from lifelines.statistics import logrank_test
import seaborn as sns
import warnings

#设置中文字体
plt.rcParams["font.family"]=["SimHei","Microsoft YaHei","Heiti TC"]
plt.rcParams["axes.unicode_minus"]=False

def load_data(file_path):
    return pd.read_excel(file_path)

    #创建9种不同的数据场景
def create_scenarios(df):
    scenarios={}

    #原始数据
    scenarios['原始孕周_原始浓度']=df.copy()

    #孕周变化
    week_plus=df.copy()
    week_plus['检测孕周（天数）']=week_plus['检测孕周（天数）']+5
    scenarios['孕周+5天_原始浓度']=week_plus

    week_minus=df.copy()
    week_minus['检测孕周（天数）']=week_minus['检测孕周（天数）']-5
    scenarios['孕周-5天_原始浓度']=week_minus

    #浓度变化
    conc_plus=df.copy()
    conc_plus['Y染色体浓度']=conc_plus['Y染色体浓度']*1.1
    scenarios['原始孕周_浓度+10%']=conc_plus

    conc_minus=df.copy()
    conc_minus['Y染色体浓度']=conc_minus['Y染色体浓度']*0.9
    scenarios['原始孕周_浓度-10%']=conc_minus

    #孕周+5天+浓度变化
    week_plus_conc_plus=week_plus.copy()
    week_plus_conc_plus['Y染色体浓度']=week_plus_conc_plus['Y染色体浓度']*1.1
    scenarios['孕周+5天_浓度+10%']=week_plus_conc_plus

    week_plus_conc_minus=week_plus.copy()
    week_plus_conc_minus['Y染色体浓度']=week_plus_conc_minus['Y染色体浓度']*0.9
    scenarios['孕周+5天_浓度-10%']=week_plus_conc_minus

    #孕周-5天+浓度变化
    week_minus_conc_plus=week_minus.copy()
    week_minus_conc_plus['Y染色体浓度']=week_minus_conc_plus['Y染色体浓度']*1.1
    scenarios['孕周-5天_浓度+10%']=week_minus_conc_plus

    week_minus_conc_minus=week_minus.copy()
    week_minus_conc_minus['Y染色体浓度']=week_minus_conc_minus['Y染色体浓度']*0.9
    scenarios['孕周-5天_浓度-10%']=week_minus_conc_minus

    return scenarios

def bmi_grouping(df):
    bins=[20.7,31.9,35.3,46.9]
    labels=['[20.7,31.9)','[31.9,35.3)','[35.3,46.9)']
    df['bmi_group']=pd.cut(df['孕妇BMI'],bins=bins,labels=labels,include_lowest=True)
    return df

    #绘制9种场景的生存曲线对比图
def plot_survival_curves_comparison(scenarios):
    fig,axes=plt.subplots(3,3,figsize=(18,15))
    axes=axes.flatten()

    kmf=KaplanMeierFitter()

    for i,(scenario_name,df) in enumerate(scenarios.items()):
        ax=axes[i]

        df['Y染色体浓度是否达标']=df['Y染色体浓度']>=0.04
        df=bmi_grouping(df)

        groups=df['bmi_group'].dropna().unique()

        def get_sort_key(group):
            start=float(str(group).split(',')[0].strip('['))
            return start

        groups=sorted(groups,key=get_sort_key)

        for group in groups:
            subset=df[df['bmi_group']==group]
            weeks=(subset['检测孕周（天数）']/7).round(1)
            kmf.fit(weeks,subset['Y染色体浓度是否达标'],label=f'BMI{group}')
            kmf.plot(ax=ax,ci_show=False)

        ax.set_title(f'{scenario_name}\n生存曲线',fontsize=12)
        ax.set_xlabel('孕周')
        ax.set_ylabel('生存概率（未达标概率）')
        ax.legend(title='BMI分组',fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('9种场景生存曲线对比.png',dpi=300,bbox_inches='tight')
    plt.show()

    #对9种场景分别进行Cox回归分析
def run_cox_regression_all_scenarios(scenarios):
    all_results=[]

    for scenario_name,df in scenarios.items():
        df['Y染色体浓度是否达标']=df['Y染色体浓度']>=0.04
        df=bmi_grouping(df)

        #准备Cox回归数据
        cph_data=df[['检测孕周（天数）','Y染色体浓度是否达标','孕妇BMI','年龄','身高','体重']].dropna()
        cph_data['检测孕周（周数）']=(cph_data['检测孕周（天数）']/7).round(1)

        if len(cph_data)<10:
            print(f"场景{scenario_name}样本量不足，跳过Cox分析")
            continue

        #进行Cox回归
        cph=CoxPHFitter()
        cph.fit(cph_data,duration_col='检测孕周（周数）',event_col='Y染色体浓度是否达标')

        #提取结果
        summary=cph.summary.copy()
        summary['场景']=scenario_name
        all_results.append(summary)

        print(f"\n==={scenario_name}Cox回归结果===")
        print(cph.summary)

    #合并所有结果
    if all_results:
        combined_results=pd.concat(all_results)
        return combined_results
    else:
        return None

    #绘制Cox回归结果对比图
def plot_cox_results_comparison(combined_results):
    variables=['孕妇BMI','年龄','身高','体重']

    fig,axes=plt.subplots(2,2,figsize=(15,12))
    axes=axes.flatten()

    for i,var in enumerate(variables):
        ax=axes[i]
        var_results=combined_results[combined_results.index==var].copy()

        if len(var_results)>0:
            #绘制风险比和置信区间
            x_pos=np.arange(len(var_results))
            ax.errorbar(x_pos,var_results['exp(coef)'],
                        yerr=[var_results['exp(coef)']-var_results['exp(coef)lower95%'],
                              var_results['exp(coef)upper95%']-var_results['exp(coef)']],
                        fmt='o',capsize=5,capthick=2,markersize=8)

            ax.axhline(y=1,color='red',linestyle='--',alpha=0.7)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(var_results['场景'],rotation=45,ha='right')
            ax.set_title(f'{var}的风险比对比')
            ax.set_ylabel('风险比(HR)')
            ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('Cox回归结果对比图.png',dpi=300,bbox_inches='tight')
    plt.show()

def main():
    file_path=r"D:\Desktop\数学建模\2025C\附件（男胎）.xlsx"
    data=load_data(file_path)

    #创建9种场景
    scenarios=create_scenarios(data)

    #绘制生存曲线对比
    plot_survival_curves_comparison(scenarios)

    #进行Cox回归分析
    cox_results=run_cox_regression_all_scenarios(scenarios)

    #绘制Cox结果对比图
    if cox_results is not None:
        print("绘制Cox回归结果对比图...")
        plot_cox_results_comparison(cox_results)

if __name__=="__main__":
    main()