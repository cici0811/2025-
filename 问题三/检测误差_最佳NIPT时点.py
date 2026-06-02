import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter
import warnings

#设置中文字体
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False


def load_data(file_path):
    return pd.read_excel(file_path)


def create_scenarios(df):
    #创建9种不同的数据场景
    scenarios = {}

    #原始数据
    scenarios['原始孕周_原始浓度'] = df.copy()

    #孕周变化
    week_plus = df.copy()
    week_plus['检测孕周（天数）'] = week_plus['检测孕周（天数）'] + 5
    scenarios['孕周+5天_原始浓度'] = week_plus

    week_minus = df.copy()
    week_minus['检测孕周（天数）'] = week_minus['检测孕周（天数）'] - 5
    scenarios['孕周-5天_原始浓度'] = week_minus

    #浓度变化
    conc_plus = df.copy()
    conc_plus['Y染色体浓度'] = conc_plus['Y染色体浓度'] * 1.1
    scenarios['原始孕周_浓度+10%'] = conc_plus

    conc_minus = df.copy()
    conc_minus['Y染色体浓度'] = conc_minus['Y染色体浓度'] * 0.9
    scenarios['原始孕周_浓度-10%'] = conc_minus

    #孕周+5天+浓度变化
    week_plus_conc_plus = week_plus.copy()
    week_plus_conc_plus['Y染色体浓度'] = week_plus_conc_plus['Y染色体浓度'] * 1.1
    scenarios['孕周+5天_浓度+10%'] = week_plus_conc_plus

    week_plus_conc_minus = week_plus.copy()
    week_plus_conc_minus['Y染色体浓度'] = week_plus_conc_minus['Y染色体浓度'] * 0.9
    scenarios['孕周+5天_浓度-10%'] = week_plus_conc_minus

    #孕周-5天+浓度变化
    week_minus_conc_plus = week_minus.copy()
    week_minus_conc_plus['Y染色体浓度'] = week_minus_conc_plus['Y染色体浓度'] * 1.1
    scenarios['孕周-5天_浓度+10%'] = week_minus_conc_plus

    week_minus_conc_minus = week_minus.copy()
    week_minus_conc_minus['Y染色体浓度'] = week_minus_conc_minus['Y染色体浓度'] * 0.9
    scenarios['孕周-5天_浓度-10%'] = week_minus_conc_minus

    return scenarios


def bmi_grouping(df):
    bins = [20.7, 31.9, 35.3, 46.9]
    labels = ['[20.7,31.9)', '[31.9,35.3)', '[35.3,46.9)']
    df['bmi_group'] = pd.cut(df['孕妇BMI'], bins=bins, labels=labels, include_lowest=True)
    return df


def cox_regression_analysis_for_group(subset):
    """对单个分组进行Cox比例风险模型分析"""
    cph_data = subset[['检测孕周（天数）', 'Y染色体浓度是否达标', '孕妇BMI', '年龄', '身高', '体重']].dropna()
    cph_data['检测孕周（周数）'] = (cph_data['检测孕周（天数）'] / 7).round(1)
    cph = CoxPHFitter()
    cph.fit(cph_data, duration_col='检测孕周（周数）', event_col='Y染色体浓度是否达标')
    return cph

#计算最佳NIPT时点
def find_optimal_nipt_time_for_group(cph, subset, acceptable_non达标_rate=0.1):
    covariate_columns = ['检测孕周（天数）', '孕妇BMI', '年龄', '身高', '体重']
    covariate_data = subset[covariate_columns].dropna()

    #计算该分组各协变量的中位数
    median_values = covariate_data.median().to_dict()

    #创建一个具有该分组中位数特征的新数据点
    new_data_point = pd.DataFrame([median_values])
    new_data_point['检测孕周（周数）'] = (new_data_point['检测孕周（天数）'] / 7).round(1)

    #预测生存曲线
    survival_curve = cph.predict_survival_function(new_data_point)

    #找到生存概率低于可接受未达标率的第一个时间点
    optimal_time = None
    for time, survival_prob in survival_curve.iloc[:, 0].items():
        if 1 - survival_prob >= acceptable_non达标_rate:
            optimal_time = time
            break

    return optimal_time

 #计算9种场景的最佳时点
def calculate_best_timepoints_for_scenarios(scenarios, acceptable_non达标_rate=0.1):
    all_best_timepoints = {}

    for scenario_name, df in scenarios.items():
        df['Y染色体浓度是否达标'] = df['Y染色体浓度'] >= 0.04
        df = bmi_grouping(df)

        scenario_timepoints = {}
        groups = df['bmi_group'].dropna().unique()

        for group in groups:
            subset = df[df['bmi_group'] == group]

            if len(subset) < 10:
                continue

            try:
                cph_model = cox_regression_analysis_for_group(subset)
                optimal_time = find_optimal_nipt_time_for_group(cph_model, subset, acceptable_non达标_rate)

                if optimal_time is not None:
                    scenario_timepoints[group] = round(optimal_time, 1)

            except:
                continue

        all_best_timepoints[scenario_name] = scenario_timepoints

    return all_best_timepoints

  #计算各场景相对于原始场景的偏差比例
def calculate_deviation_percentage(all_best_timepoints):
    if not all_best_timepoints or '原始孕周_原始浓度' not in all_best_timepoints:
        return None

    base_scenario = all_best_timepoints['原始孕周_原始浓度']
    deviation_results = []

    for scenario_name, timepoints in all_best_timepoints.items():
        for group, timepoint in timepoints.items():
            if group in base_scenario:
                base_time = base_scenario[group]
                if base_time > 0:  # 避免除以零
                    deviation_percent = ((timepoint - base_time) / base_time) * 100
                else:
                    deviation_percent = np.nan

                deviation_results.append({
                    '场景': scenario_name,
                    'BMI分组': group,
                    '最佳时点(周)': timepoint,
                    '基准时点(周)': base_time,
                    '偏差(周)': round(timepoint - base_time, 2),
                    '偏差比例(%)': round(deviation_percent, 2)
                })

    return pd.DataFrame(deviation_results)

def main():
    file_path = r"D:\Desktop\数学建模\2025C\附件（男胎）.xlsx"
    data = load_data(file_path)

    #创建9种场景
    scenarios = create_scenarios(data)

    #计算最佳时点结果
    best_timepoints = calculate_best_timepoints_for_scenarios(scenarios, acceptable_non达标_rate=0.1)

    if best_timepoints:
        #计算偏差比例
        deviation_df = calculate_deviation_percentage(best_timepoints)

        if deviation_df is not None:
            #保存结果到Excel
            with pd.ExcelWriter('9种场景最佳NIPT时点及偏差分析.xlsx') as writer:
                #保存原始数据
                original_data = []
                for scenario_name, timepoints in best_timepoints.items():
                    for group, timepoint in timepoints.items():
                        original_data.append({
                            '场景': scenario_name,
                            'BMI分组': group,
                            '最佳时点(周)': timepoint
                        })
                pd.DataFrame(original_data).to_excel(writer, sheet_name='原始时点数据', index=False)

                #保存偏差分析
                deviation_df.to_excel(writer, sheet_name='偏差分析', index=False)

                #创建汇总表
                summary_df = deviation_df.pivot_table(
                    values=['偏差(周)', '偏差比例(%)'],
                    index='场景',
                    columns='BMI分组',
                    aggfunc='mean'
                )
                summary_df.to_excel(writer, sheet_name='偏差汇总')

            print("分析完成，结果已保存到'9种场景最佳NIPT时点及偏差分析.xlsx'")

if __name__ == "__main__":
    main()