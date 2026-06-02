import pandas as pd

file_path=r"D:\Desktop\数学建模\2025C\附件_男（天数转换后）.xlsx"
df=pd.read_excel(file_path)

#将末次月经和检测日期列转换为日期格式
df['末次月经']=pd.to_datetime(df['末次月经'],errors='coerce').dt.strftime('%Y/%m/%d')
df['检测日期']=pd.to_datetime(df['检测日期'],format='%Y%m%d').dt.strftime('%Y/%m/%d')

#计算检测日期-末次月经的天数
days_diff=(pd.to_datetime(df['检测日期'])-pd.to_datetime(df['末次月经'])).dt.days

insert_index=df.columns.get_loc('检测孕周（天数）')

#在检测孕周（天数）列前插入新列
df.insert(insert_index,'检测日期与末次月经天数差',days_diff)

new_file_path=r"D:\Desktop\数学建模\2025C\附件_男（检测孕周误差）.xlsx"
df.to_excel(new_file_path,index=False)