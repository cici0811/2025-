import pandas as pd

file_path=r"D:\Desktop\数学建模\2025C\附件_男1.xlsx"
df=pd.read_excel(file_path)

#将孕周数据转换为天数
def weeks_to_days(week_str):
    if isinstance(week_str,str):
        week_str=week_str.lower()
        parts=week_str.replace('w','').split('+')
        weeks=int(parts[0])
        if len(parts)>1 and parts[1]:
            days=int(parts[1])
        else:
            days=0
        return weeks*7+days
    return week_str

df['检测孕周']=df['检测孕周'].apply(weeks_to_days)

new_file_path=r"D:\Desktop\数学建模\2025C\附件_男（天数转换后）.xlsx"
df.to_excel(new_file_path,index=False)