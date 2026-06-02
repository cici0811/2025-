import pandas as pd
from scipy.stats import spearmanr

# 读取 Excel 文件
file_path = r"D:\Desktop\数学建模\2025C\附件（男胎）.xlsx"
df = pd.read_excel(file_path)

# 计算 Y 染色体与 BMI 的斯皮尔曼相关系数和 p 值
corr_y_bmi, p_value_y_bmi = spearmanr(df['Y染色体浓度'], df['孕妇BMI'])

# 计算 Y 染色体与孕周期的斯皮尔曼相关系数和 p 值
corr_y_pregnancy, p_value_y_pregnancy = spearmanr(df['Y染色体浓度'], df['检测孕周（天数）'])

print(f"Y染色体与BMI的spearman相关系数为: {corr_y_bmi}，p值为: {p_value_y_bmi}")
print(f"Y染色体与孕周期的spearman相关系数为: {corr_y_pregnancy}，p值为: {p_value_y_pregnancy}")